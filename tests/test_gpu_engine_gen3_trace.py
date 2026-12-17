"""Gen 3 batch A3: the Trace public writer over every Gen 3 ability, through the admitted path; no games or replay.

Simulator (Showdown at the engine pin): Gen 3 Trace (data/mods/gen3/abilities.ts:232-243) copies the random foe's current
ability with setAbility (sim/pokemon.ts:1931-1969), which prints '-ability|X|<new>|<old>|[from] ability: Trace|[of] Y'
(:1957) and never starts the copy in Gen 3 (:1964). No Gen 3 ability (nums 1-76, sim/dex-abilities.ts:52-67) is
refused, Trace itself included.

Engine rule (gpu_engine/engine_trace_callbacks.py): a copy is supported exactly when the copied ability is one of the 76
and the admitted public catalog gives it a positive id. mechanics_guard.compile_admitted_tables writes that mask into
the engine entry table before any public catalog binds it. The metadata-only legacy tables (entry.from_metadata, used
by test_gpu_engine_trace_owning_event and the two measured-Trace tests) keep their closed masks.
"""
from copy import deepcopy
import json
import shutil
import subprocess
from types import SimpleNamespace as NS
from typing import NamedTuple
import unittest
from unittest.mock import patch

import jax
import jax.numpy as j
import numpy as np

from gpu_engine import entry, mechanics_guard, transition, engine_device_observation
from gpu_engine import engine_trace_callbacks as trace, engine_public_events as events
from gpu_engine import engine_lifecycle_callbacks as life, engine_execution_completeness as ex
from gpu_engine import engine_full_v4_event_device as full, engine_public_event_device as base
from gpu_engine import public_belief, public_wire, v4_encoder as v4
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero import mechanics_revision, set_source
from pokezero.category_vocab import CategoryVocabulary
from pokezero.dex import normalize_id
from pokezero.randbat import Gen3RandbatSource, Gen3RandbatSpeciesUniverse, Gen3RandbatVariant, RandbatSourceMetadata
import test_gpu_engine_trace_measured_targets as targets


# (num, id, display name): every Gen 3 ability. Each name is the `name:` field of data/abilities.ts at the cited line;
# num is the `num:` field two lines below it (Early Bird: three lines, data/abilities.ts:1128-1131).
SIMULATOR_ROWS = (
    (1, 'stench', 'Stench'),                # data/abilities.ts:4628
    (2, 'drizzle', 'Drizzle'),              # data/abilities.ts:1084
    (3, 'speedboost', 'Speed Boost'),       # data/abilities.ts:4462
    (4, 'battlearmor', 'Battle Armor'),     # data/abilities.ts:358
    (5, 'sturdy', 'Sturdy'),                # data/abilities.ts:4698
    (6, 'damp', 'Damp'),                    # data/abilities.ts:825
    (7, 'limber', 'Limber'),                # data/abilities.ts:2383
    (8, 'sandveil', 'Sand Veil'),           # data/abilities.ts:4019
    (9, 'static', 'Static'),                # data/abilities.ts:4555
    (10, 'voltabsorb', 'Volt Absorb'),      # data/abilities.ts:5361
    (11, 'waterabsorb', 'Water Absorb'),    # data/abilities.ts:5384
    (12, 'oblivious', 'Oblivious'),         # data/abilities.ts:3037
    (13, 'cloudnine', 'Cloud Nine'),        # data/abilities.ts:559
    (14, 'compoundeyes', 'Compound Eyes'),  # data/abilities.ts:674
    (15, 'insomnia', 'Insomnia'),           # data/abilities.ts:2189
    (16, 'colorchange', 'Color Change'),    # data/abilities.ts:584
    (17, 'immunity', 'Immunity'),           # data/abilities.ts:2111
    (18, 'flashfire', 'Flash Fire'),        # data/abilities.ts:1379
    (19, 'shielddust', 'Shield Dust'),      # data/abilities.ts:4235
    (20, 'owntempo', 'Own Tempo'),          # data/abilities.ts:3166
    (21, 'suctioncups', 'Suction Cups'),    # data/abilities.ts:4709
    (22, 'intimidate', 'Intimidate'),       # data/abilities.ts:2209
    (23, 'shadowtag', 'Shadow Tag'),        # data/abilities.ts:4170
    (24, 'roughskin', 'Rough Skin'),        # data/abilities.ts:3946
    (25, 'wonderguard', 'Wonder Guard'),    # data/abilities.ts:5580
    (26, 'levitate', 'Levitate'),           # data/abilities.ts:2314
    (27, 'effectspore', 'Effect Spore'),    # data/abilities.ts:1175
    (28, 'synchronize', 'Synchronize'),     # data/abilities.ts:4879
    (29, 'clearbody', 'Clear Body'),        # data/abilities.ts:539
    (30, 'naturalcure', 'Natural Cure'),    # data/abilities.ts:2890
    (31, 'lightningrod', 'Lightning Rod'),  # data/abilities.ts:2364
    (32, 'serenegrace', 'Serene Grace'),    # data/abilities.ts:4140
    (33, 'swiftswim', 'Swift Swim'),        # data/abilities.ts:4826
    (34, 'chlorophyll', 'Chlorophyll'),     # data/abilities.ts:519
    (35, 'illuminate', 'Illuminate'),       # data/abilities.ts:2052
    (36, 'trace', 'Trace'),                 # data/abilities.ts:5159
    (37, 'hugepower', 'Huge Power'),        # data/abilities.ts:1893
    (38, 'poisonpoint', 'Poison Point'),    # data/abilities.ts:3353
    (39, 'innerfocus', 'Inner Focus'),      # data/abilities.ts:2164
    (40, 'magmaarmor', 'Magma Armor'),      # data/abilities.ts:2512
    (41, 'waterveil', 'Water Veil'),        # data/abilities.ts:5455
    (42, 'magnetpull', 'Magnet Pull'),      # data/abilities.ts:2530
    (43, 'soundproof', 'Soundproof'),       # data/abilities.ts:4449
    (44, 'raindish', 'Rain Dish'),          # data/abilities.ts:3767
    (45, 'sandstream', 'Sand Stream'),      # data/abilities.ts:4002
    (46, 'pressure', 'Pressure'),           # data/abilities.ts:3446
    (47, 'thickfat', 'Thick Fat'),          # data/abilities.ts:5041
    (48, 'earlybird', 'Early Bird'),        # data/abilities.ts:1128
    (49, 'flamebody', 'Flame Body'),        # data/abilities.ts:1326
    (50, 'runaway', 'Run Away'),            # data/abilities.ts:3952
    (51, 'keeneye', 'Keen Eye'),            # data/abilities.ts:2274
    (52, 'hypercutter', 'Hyper Cutter'),    # data/abilities.ts:1952
    (53, 'pickup', 'Pickup'),               # data/abilities.ts:3278
    (54, 'truant', 'Truant'),               # data/abilities.ts:5209
    (55, 'hustle', 'Hustle'),               # data/abilities.ts:1922
    (56, 'cutecharm', 'Cute Charm'),        # data/abilities.ts:807
    (57, 'plus', 'Plus'),                   # data/abilities.ts:3327
    (58, 'minus', 'Minus'),                 # data/abilities.ts:2653
    (59, 'forecast', 'Forecast'),           # data/abilities.ts:1501
    (60, 'stickyhold', 'Sticky Hold'),      # data/abilities.ts:4642
    (61, 'shedskin', 'Shed Skin'),          # data/abilities.ts:4198
    (62, 'guts', 'Guts'),                   # data/abilities.ts:1779
    (63, 'marvelscale', 'Marvel Scale'),    # data/abilities.ts:2542
    (64, 'liquidooze', 'Liquid Ooze'),      # data/abilities.ts:2412
    (65, 'overgrow', 'Overgrow'),           # data/abilities.ts:3140
    (66, 'blaze', 'Blaze'),                 # data/abilities.ts:476
    (67, 'torrent', 'Torrent'),             # data/abilities.ts:5073
    (68, 'swarm', 'Swarm'),                 # data/abilities.ts:4793
    (69, 'rockhead', 'Rock Head'),          # data/abilities.ts:3914
    (70, 'drought', 'Drought'),             # data/abilities.ts:1094
    (71, 'arenatrap', 'Arena Trap'),        # data/abilities.ts:211
    (72, 'vitalspirit', 'Vital Spirit'),    # data/abilities.ts:5347
    (73, 'whitesmoke', 'White Smoke'),      # data/abilities.ts:5500
    (74, 'purepower', 'Pure Power'),        # data/abilities.ts:3614
    (75, 'shellarmor', 'Shell Armor'),      # data/abilities.ts:4225
    (76, 'airlock', 'Air Lock'),            # data/abilities.ts:106
)

# targets.ABILITIES = ('_none','trace','levitate','pressure','sturdy','naturalcure','oblivious','forecast','unmappedfixture')
TRACE, LEVITATE, PRESSURE, STURDY, NATURALCURE, OBLIVIOUS, FORECAST, UNMAPPED = range(1, 9)
REV = ENGINE_MECHANICS_REVISION


class Gen3TraceTableTests(unittest.TestCase):
    def test_table_equals_simulator_literals(self):
        self.assertEqual(trace.GEN3_ABILITIES, SIMULATOR_ROWS)
        # sim/dex-abilities.ts:52-67: gen 3 is 1 <= num < 77; one row per num, Trace (36) included.
        self.assertEqual([num for num, _, _ in SIMULATOR_ROWS], list(range(1, 77)))
        self.assertEqual(len({ability for _, ability, _ in SIMULATOR_ROWS}), 76)
        for _, ability, name in SIMULATOR_ROWS:
            self.assertEqual(normalize_id(name), ability)
        self.assertEqual(dict(trace.GEN3_TRACE_NAMES), {ability: name for _, ability, name in SIMULATOR_ROWS})
        self.assertEqual(trace.GEN3_TRACE_NAMES['trace'], 'Trace')
        with self.assertRaises(TypeError):
            trace.GEN3_TRACE_NAMES['ironfist'] = 'Iron Fist'

    def test_simulator_dex_rows_and_all_76_trace_lines(self):
        # Runner: needs node and the built simulator checkout at the engine's pin.
        node = shutil.which('node')
        if node is None:
            self.skipTest('node unavailable')
        from _showdown_root import engine_showdown_root
        root = engine_showdown_root()
        script = r'''
const path=require('node:path');const root=process.argv[1];
const {Dex}=require(path.join(root,'dist/sim/dex.js'));const {Pokemon}=require(path.join(root,'dist/sim/pokemon.js'));
const dex=Dex.mod('gen3');const trace=dex.abilities.get('trace');
const rows=dex.abilities.all().filter(a=>a.exists&&a.num>=1&&a.gen<=3).map(a=>[a.num,a.id,a.name,!!a.flags.cantsuppress]);
rows.sort((x,y)=>x[0]-y[0]);const copies=[];
for(const row of rows){const lines=[],calls=[];const donor={getAbility:()=>dex.abilities.get(row[1]),fainted:false,toString:()=> 'p2a: Donor'};
const battle={gen:3,dex,effect:trace,runEvent:()=>true,singleEvent:id=>calls.push(id),initEffectState:x=>x,add:(...xs)=>lines.push(xs.map(String).join('|'))};
const p={hp:267,ability:'trace',abilityState:{},battle,side:{randomFoe:()=>donor},getAbility(){return dex.abilities.get(this.ability)},setAbility:Pokemon.prototype.setAbility,toString:()=> 'p1a: Actor'};
trace.onStart.call(battle,p);copies.push({ability:p.ability,lines,calls});}
process.stdout.write(JSON.stringify({rows,copies,update:typeof trace.onUpdate,priority:trace.onSwitchInPriority}));
'''
        actual = json.loads(subprocess.check_output([node, '-e', script, str(root)], text=True))
        self.assertEqual([tuple(r[:3]) for r in actual['rows']], list(SIMULATOR_ROWS))
        # sim/pokemon.ts:1940: no Gen 3 ability blocks setAbility by cantsuppress.
        self.assertEqual([r[1] for r in actual['rows'] if r[3]], [])
        # data/mods/gen3/abilities.ts:234-235: no inherited onUpdate (no notrace check); SwitchIn priority 1.
        self.assertEqual((actual['update'], actual['priority']), ('undefined', 1))
        # All 76 copies: the line names the copy by display name (sim/pokemon.ts:1957), Trace -> Trace included,
        # the old ability's End runs and the copy never starts (:1946, :1964).
        self.assertEqual(len(actual['copies']), 76)
        for (_, ability, name), copy in zip(SIMULATOR_ROWS, actual['copies']):
            self.assertEqual(copy, dict(ability=ability, calls=['End'],
                lines=[f'-ability|p1a: Actor|{name}|Trace|[from] ability: Trace|[of] p2a: Donor']), ability)


class _Engine(NamedTuple):
    entry: object


class Gen3TraceHostRuleTests(unittest.TestCase):
    NAMES = ['_none', 'trace', 'levitate', 'pressure', 'forecast', 'intimidate', 'unmappedfixture', 'sturdy', 'ironfist']
    IDS = {'_none': 9, 'trace': 2, 'levitate': 3, 'pressure': 4, 'forecast': 5, 'intimidate': 6,
           'unmappedfixture': 7, 'ironfist': 8}

    def legacy(self, names=None):
        names = self.NAMES if names is None else names
        meta = {'vocabulary': {'abilities': list(names), 'types': ['_none', 'normal', 'flying', 'ground'],
                               'items': ['_none'], 'moves': ['_none', 'tackle', 'spikes']}}
        return _Engine(entry.from_metadata(meta))

    def test_rule_is_gen3_numbers_intersected_with_positive_public_ids(self):
        # Row 0 never; Trace itself admitted; unmappedfixture and Iron Fist (num 89, Gen 4) are not Gen 3 even with an
        # id; Sturdy is Gen 3 but has no public id here.
        self.assertEqual(trace.admitted_trace_copy(self.NAMES, self.IDS).tolist(),
                         [False, True, True, True, True, True, False, False, False])
        # Unmapped Forecast stays unknown; mapped Forecast is admitted.
        without = {k: v for k, v in self.IDS.items() if k != 'forecast'}
        self.assertFalse(bool(trace.admitted_trace_copy(self.NAMES, without)[4]))
        self.assertTrue(bool(trace.admitted_trace_copy(self.NAMES, self.IDS)[4]))
        # Names are normalized before the lookup.
        self.assertEqual(trace.admitted_trace_copy(['_none', 'Natural Cure'], {'naturalcure': 3}).tolist(), [False, True])

    def test_invalid_public_ids_stay_unknown(self):
        for bad in (0, -2, True, False, '5', 5.0, None, np.int32(5)):
            self.assertEqual(trace.admitted_trace_copy(['_none', 'intimidate'], {'intimidate': bad}).tolist(),
                             [False, False], repr(bad))
        for names, ids in ((None, self.IDS), (self.NAMES, None), ('trace', self.IDS), (self.NAMES, [('trace', 2)])):
            with self.assertRaises(ValueError):
                trace.admitted_trace_copy(names, ids)

    def test_replacement_is_a_new_table_and_never_mutates(self):
        legacy = self.legacy()
        before = np.asarray(legacy.entry.trace_copy).copy()
        admitted = trace.with_admitted_trace_copy(legacy, self.NAMES, self.IDS)
        self.assertIsNot(admitted, legacy)
        self.assertEqual(np.asarray(legacy.entry.trace_copy).tolist(), before.tolist())
        # entry.py:55 legacy mask is Sturdy/Natural Cure/Oblivious only.
        self.assertEqual(before.tolist(), [n in ('sturdy',) for n in self.NAMES])
        self.assertEqual(np.asarray(admitted.entry.trace_copy).tolist(),
                         [False, True, True, True, True, True, False, False, False])
        for name in admitted.entry._fields:
            if name != 'trace_copy':
                self.assertIs(getattr(admitted.entry, name), getattr(legacy.entry, name), name)
        # A table without an entry table (or without its copy mask) is returned as it is.
        plain = NS()
        self.assertIs(trace.with_admitted_trace_copy(plain, self.NAMES, self.IDS), plain)
        masked = _Engine(legacy.entry._replace(trace_copy=None))
        self.assertIs(trace.with_admitted_trace_copy(masked, self.NAMES, self.IDS), masked)

    def test_absent_namespace_refuses_every_copy_and_measured_masks_cannot_bypass(self):
        legacy = self.legacy()
        for names, ids in ((None, self.IDS), (self.NAMES, None)):
            self.assertIsNone(trace.with_admitted_trace_copy(legacy, names, ids).entry.trace_copy)
        # A Trace holder row plus a Levitate or Pressure row without a positive public id: the callback's separate
        # measured masks (engine_trace_callbacks.py:35-37) would admit an unmapped copy, so admission refuses.
        for missing in ('levitate', 'pressure'):
            ids = {k: v for k, v in self.IDS.items() if k != missing}
            with self.assertRaisesRegex(ValueError, 'measured copy mask row'):
                trace.with_admitted_trace_copy(legacy, self.NAMES, ids)
            with self.assertRaisesRegex(mechanics_guard.EngineMechanicsMismatch, '^ctx: Trace copy admission'):
                mechanics_guard._admit_trace_copy(legacy, {'vocabulary': {'abilities': self.NAMES}},
                                                  NS(abilities=NS(ids=ids)), context='ctx')
        # No Trace holder row: no copy can happen, so nothing refuses.
        names = [n if n != 'trace' else 'synchronize' for n in self.NAMES]
        ids = {k: v for k, v in self.IDS.items() if k != 'pressure'}
        self.assertFalse(bool(np.asarray(trace.with_admitted_trace_copy(self.legacy(names), names, ids).entry.trace_copy)[3]))
        with self.assertRaisesRegex(ValueError, 'differ from the entry table rows'):
            trace.with_admitted_trace_copy(legacy, self.NAMES[:-1], self.IDS)


class Gen3TraceAdmittedTests(unittest.TestCase):
    """The measured-targets fixture, with its engine table admitted by mechanics_guard.compile_admitted_tables."""

    @classmethod
    def setUpClass(cls):
        targets.TraceMeasuredTargetsTests.setUpClass()
        t = targets.TraceMeasuredTargetsTests
        cls.metadata, cls.legacy_engine, cls.unmapped = t.metadata, t.engine, t.catalog
        # Mapped catalog: Gengar may also hold Forecast and Articuno Trace, so both have public ids.
        variants = {}
        for name, level, abilities in zip(targets.NAMES, (80, 74, 80), (('Trace',), ('Levitate', 'Forecast'), ('Pressure', 'Trace'))):
            variants[name] = Gen3RandbatSpeciesUniverse(name, level, tuple(Gen3RandbatVariant(
                'literal-' + name + '-' + normalize_id(a), 'fixture', name, 'fixture', level, ('Protect',), a, 'Leftovers')
                for a in abilities))
        source = public_belief.compile_source(Gen3RandbatSource(RandbatSourceMetadata(
            'gen3randombattle', 3, None, None, None, 'literal-gen3-trace-mapped'), variants))
        cls.mapped = v4.compile_encoder(source, cls.unmapped.dex, CategoryVocabulary(tuple(sorted(set(cls.unmapped.vocabulary.tokens)))),
            checkpoint_sha256='a' * 64, feature_masks=targets.fixture.encoder_fixture.V4EncoderTests.masks, simulator_revision=REV)
        from test_engine_mechanics_guard import _real_december_sources
        _, cls.compiled_source = _real_december_sources()
        cls.declared = deepcopy(cls.metadata)
        cls.declared.update(source_commit_label=REV, mechanics_revision=REV)
        set_source.write_declaration(cls.declared, 'sets-24c80eef')
        mechanics_revision.write_declaration(cls.declared, REV)
        cls.cases = {key: cls.case(catalog) for key, catalog in (('unmapped', cls.unmapped), ('mapped', cls.mapped))}

    @classmethod
    def host(cls, catalog):
        # The admission owner reads the catalog's source (the registered December source) and its public ability ids.
        return NS(source=cls.compiled_source, masks=NS(switch_legality='request'), abilities=catalog.abilities)

    @classmethod
    def admit(cls, catalog):
        from tests.test_gpu_engine_v2_collector import StandInObservationTables
        with patch.object(transition, 'tables_from_metadata', return_value=cls.legacy_engine), \
                patch.object(engine_device_observation, 'compile_tables', return_value=StandInObservationTables()):
            engine, _ = mechanics_guard.compile_admitted_tables(cls.declared, cls.host(catalog), declared=REV,
                                                                context='gen3 trace fixture')
        return engine

    @classmethod
    def case(cls, catalog):
        c = targets.TraceMeasuredTargetsTests()
        c.catalog = catalog
        c.engine = cls.admit(catalog)
        c.table = c.engine.entry
        c.producer = events.compile_catalog(cls.metadata, c.engine, public_moves=catalog.moves, dex=catalog.dex,
                                            exposure=targets.fixture.engine_fixture.EnginePublicEventsTests.exposure)
        projector = base.compile_projector(c.producer, expected_binding=c.producer.binding,
                                           expected_engine_binding=np.array(c.producer.engine_binding, np.uint32))
        c.adapter = full.compile_adapter(cls.metadata, projector, catalog=catalog)
        c.account = ex.compile_accounting(c.adapter)
        return c

    def tape(self, c, state):
        cursor = c.fresh(state)
        tape = life._tape(cursor, c.producer, 64)
        tape = ex.begin_on_tape(tape, ex.initialize(cursor.stream_id, compiled=c.account), c.account.device,
                                active=j.ones(2, bool))
        for side in (0, 1):
            tape = life._reveal(tape, state, j.full(2, side, j.int32), j.full(2, -1, j.int32), j.zeros(2, j.int32),
                                eligible=j.ones(2, bool), replacement=j.zeros(2, bool), baton=j.zeros(2, bool),
                                initial=True)
        return tape

    @staticmethod
    def foes(state, row0, row1):
        return state._replace(ability=state.ability.at[0, 1, 0].set(row0).at[1, 1, 0].set(row1),
                              base_ability=state.base_ability.at[0, 1, 0].set(row0).at[1, 1, 0].set(row1))

    def test_admitted_masks_equal_device_rows_for_both_catalogs(self):
        expected = {'unmapped': (TRACE, LEVITATE, PRESSURE, NATURALCURE),
                    'mapped': (TRACE, LEVITATE, PRESSURE, NATURALCURE, FORECAST)}
        for key, rows in expected.items():
            c = self.cases[key]
            want = [i in rows for i in range(len(targets.ABILITIES))]
            self.assertEqual(np.asarray(c.table.trace_copy).tolist(), want, key)
            self.assertEqual((np.asarray(c.adapter.device.causal.trace_public_ability) > 0).tolist(), want, key)
            self.assertEqual((np.asarray(c.adapter.device.trace_copy) > 0).tolist(), want, key)
            for i in rows:
                self.assertEqual(int(c.adapter.device.causal.trace_public_ability[i]),
                                 c.catalog.abilities.ids[targets.ABILITIES[i]], key)
            # The measured Levitate/Pressure masks add nothing beyond the admitted rule.
            supported = np.asarray(c.table.trace_copy | c.table.levitate | c.table.pressure)
            self.assertEqual(supported.tolist(), want, key)
        # Admission did not touch the metadata-only legacy table.
        self.assertEqual(np.asarray(self.legacy_engine.entry.trace_copy).tolist(),
                         [False, False, False, False, True, True, True, False, False])

    def test_later_catalog_pairing_requires_the_same_mask(self):
        from tests.test_gpu_engine_v2_collector import StandInObservationTables
        engine = self.cases['unmapped'].engine
        with patch.object(engine_device_observation, 'compile_tables', return_value=StandInObservationTables()):
            mechanics_guard.compile_admitted_observation_tables(self.declared, self.host(self.unmapped),
                engine_tables=engine, declared=REV, context='same')
            with self.assertRaisesRegex(mechanics_guard.EngineMechanicsMismatch, '^other: engine_tables Trace copy mask differs'):
                mechanics_guard.compile_admitted_observation_tables(self.declared, self.host(self.mapped),
                    engine_tables=engine, declared=REV, context='other')

    def test_forged_namespace_without_measured_ids_refuses_admission(self):
        from tests.test_gpu_engine_v2_collector import StandInObservationTables
        ids = {k: v for k, v in self.unmapped.abilities.ids.items() if k != 'pressure'}
        forged = NS(source=self.compiled_source, masks=NS(switch_legality='request'), abilities=NS(ids=ids))
        with patch.object(transition, 'tables_from_metadata', return_value=self.legacy_engine), \
                patch.object(engine_device_observation, 'compile_tables', return_value=StandInObservationTables()):
            with self.assertRaisesRegex(mechanics_guard.EngineMechanicsMismatch, '^forged: Trace copy admission'):
                mechanics_guard.compile_admitted_tables(self.declared, forged, declared=REV, context='forged')

    def test_unmapped_forecast_stays_unknown_and_trace_copying_trace_is_written(self):
        c = self.cases['unmapped']
        state = c.state()
        tape = self.tape(c, state)
        state = self.foes(state, FORECAST, TRACE)
        after, _, out = entry.enter(state, 0, c.table, eligible=j.ones(2, bool), hazards=False, _weather_trace=tape)
        # Row 0: Forecast has no public id in this catalog: UNKNOWN_TRACE and no TRACE_COPY word.
        self.assertTrue(int(out.refusal[0]) & trace.UNKNOWN_TRACE)
        self.assertEqual(out.words[0, :, 0].tolist().count(trace.TRACE_COPY), 0)
        # Row 1: Trace copies the foe's Trace (data/mods/gen3/abilities.ts:236-241; sim/pokemon.ts:1957).
        self.assertFalse(int(out.refusal[1]) & trace.UNKNOWN_TRACE)
        at = out.words[1, :, 0].tolist().index(trace.TRACE_COPY)
        self.assertEqual(out.words[1, at].tolist(), [27, TRACE, TRACE, 0, 0, 1, 0, TRACE, 0, 0])
        self.assertEqual(out.execution.ledger.stage[:, 0].tolist(), [1, 2])
        # The state copy is generic and unchanged (entry.py run_switch_trace).
        self.assertEqual(after.ability[:, 0, 0].tolist(), [FORECAST, TRACE])
        plain, _ = entry.enter(state, 0, c.table, eligible=j.ones(2, bool), hazards=False)
        for a, b in zip(jax.tree.leaves(after), jax.tree.leaves(plain)):
            np.testing.assert_array_equal(a, b)
        # The metadata-only legacy table still refuses Trace -> Trace (test_gpu_engine_trace_owning_event.py:84-87).
        _, _, old = entry.enter(state, 0, self.legacy_engine.entry, eligible=j.ones(2, bool), hazards=False,
                                _weather_trace=self.tape(c, c.state()))
        self.assertTrue(int(old.refusal[1]) & trace.UNKNOWN_TRACE)

    def test_mapped_forecast_levitate_pressure_and_negatives(self):
        c = self.cases['mapped']
        for rows, ok in (((FORECAST, TRACE), (True, True)), ((LEVITATE, PRESSURE), (True, True)),
                         ((UNMAPPED, STURDY), (False, False)), ((OBLIVIOUS, NATURALCURE), (False, True))):
            with self.subTest(rows=rows):
                state = c.state()
                tape = self.tape(c, state)
                state = self.foes(state, *rows)
                after, _, out = entry.enter(state, 0, c.table, eligible=j.ones(2, bool), hazards=False, _weather_trace=tape)
                for row, (copied, good) in enumerate(zip(rows, ok)):
                    self.assertEqual(not (int(out.refusal[row]) & trace.UNKNOWN_TRACE), good, (row, copied))
                    words = out.words[row, :, 0].tolist()
                    self.assertEqual(words.count(trace.TRACE_COPY), int(good), (row, copied))
                    if good:
                        self.assertEqual(out.words[row, words.index(trace.TRACE_COPY)].tolist(),
                                         [27, TRACE, copied, 0, 0, 1, 0, copied, 0, 0])
                self.assertEqual(after.ability[:, 0, 0].tolist(), list(rows))
        # A forged actor identity stays unknown even for a mapped copy; a prior refusal is kept.
        state = c.state()
        tape = self.tape(c, state)
        state = self.foes(state, FORECAST, TRACE)
        forged = tape._replace(cursor=tape.cursor._replace(physical_active=tape.cursor.physical_active.at[1, 0].set(1)),
                               refusal=tape.refusal.at[0].set(64))
        _, _, bad = entry.enter(state, 0, c.table, eligible=j.ones(2, bool), hazards=False, _weather_trace=forged)
        self.assertTrue(int(bad.refusal[1]) & trace.UNKNOWN_TRACE)
        self.assertEqual(bad.words[1, :, 0].tolist().count(trace.TRACE_COPY), 0)
        self.assertTrue(int(bad.refusal[0]) & 64)

    def test_mapped_forecast_and_trace_copying_trace_both_full_owners(self):
        # Row 0: Porygon2 (Trace) traces Gengar holding Forecast. Row 1: Articuno holds Trace; it is faster (Spe 182
        # against Porygon2's 142 at L80), so it copies Porygon2's Trace first, then Porygon2 copies Articuno's Trace.
        c = self.cases['mapped']
        state = self.foes(c.state(), FORECAST, TRACE)
        cursor = c.fresh(state)
        binding = np.array(c.producer.engine_binding, np.uint32)
        actual = life.initialize_with_lifecycle(state, c.engine, cursor=cursor, catalog=c.producer,
            expected_binding=c.producer.binding, expected_engine_binding=binding, tie_coin=j.zeros(2, j.int32),
            execution_compiled=c.account)
        plain = targets.fixture.engine_fixture.EnginePublicEventsTests.t.initialize(state, c.engine, tie_coin=j.zeros(2, j.int32))
        for a, b in zip(jax.tree.leaves(actual.state), jax.tree.leaves(plain)):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(actual.state.ability[:, 0, 0].tolist(), [FORECAST, TRACE])
        self.assertEqual(int(actual.state.ability[1, 1, 0]), TRACE)
        self.assertEqual((actual.callbacks.refusal & ~1).tolist(), [0, 0])
        tape = actual.callbacks
        counts = [list(np.asarray(tape.words[row, :int(tape.count[row]), 0])).count(trace.TRACE_COPY) for row in range(2)]
        self.assertEqual(counts, [1, 2])
        ledger = tape.execution.ledger
        consume = jax.jit(lambda stream, public: ex.consume_frame_device(ledger, actual, stream, public, active=j.ones(2, bool),
            tables=c.account.device, adapter_tables=c.adapter.device, catalog=c.catalog))
        owners = []
        for owner in (0, 1):
            stream = full.register(tape.stream_id, j.full(2, owner, j.int32), compiled=c.adapter)
            public = v4.initialize(c.catalog, stream_ids=tape.stream_id, owner_sides=j.full(2, owner, j.int32))
            account, consumed = consume(stream, public)
            owners.append(account)
            self.assertEqual(consumed.projection.error.tolist(), [0, 0])
            self.assertEqual(account.stage[:, 0].tolist(), [3, 3])
            for row, donor in enumerate(('Gengar', 'Articuno')):
                level = 74 if row == 0 else 80
                hp = int(state.hp[row, 1, 0])
                own_hp = 267
                lines = [f'|switch|p1a: Porygon2|Porygon2, L80|{own_hp if owner == 0 else 100}/{own_hp if owner == 0 else 100}',
                         f'|switch|p2a: {donor}|{donor}, L{level}' + (', M' if row == 0 else '') + f'|{hp if owner == 1 else 100}/{hp if owner == 1 else 100}']
                if row == 0:
                    lines += ['|-ability|p1a: Porygon2|Forecast|Trace|[from] ability: Trace|[of] p2a: Gengar']
                else:
                    lines += ['|-ability|p2a: Articuno|Trace|Trace|[from] ability: Trace|[of] p1a: Porygon2',
                              '|-ability|p1a: Porygon2|Trace|Trace|[from] ability: Trace|[of] p2a: Articuno']
                lines += ['|turn|1']
                _, packets = public_wire.project_lines(public_wire.WireState(), lines, **v4.wire_kwargs(c.catalog))
                expected = np.array([event.words() for packet in packets for event in packet.events], np.int32)
                np.testing.assert_array_equal(c.f.words(consumed.projection, row), expected)
        _, good = ex.join_consumed_owners(*owners, tables=c.account.device)
        self.assertEqual(good.tolist(), [True, True])


if __name__ == '__main__':
    unittest.main()
