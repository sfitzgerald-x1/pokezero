"""The Encore and Forecast field anchors of the observation-parity check (gpu_engine/a2_anchors_more.py).

Stdlib only: authored serialized battles, requests and reader facts. Each anchor must pass a correct reader, catch a
fault shared by two readers (the case a view-against-view comparison cannot see) and a one-reader fault, and refuse
to read the simulator's private Encore duration.
"""
import ast
import pathlib
import sys
import unittest
from typing import NamedTuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpu_engine import a2_anchors_more as more  # noqa: E402
from gpu_engine import a2_records as rec  # noqa: E402


class _ActiveFacts(NamedTuple):   # the v1.1 shape, used until a2_records carries it
    species_forme: str
    types: tuple
    volatiles: tuple
    encore_elapsed: object
    legal: tuple
    encore_col: object = None
    carry_types: object = None


class _PublicFacts(NamedTuple):
    reader: str
    observer: int
    opponent: tuple
    own: tuple
    own_move_pp_fraction: tuple
    refusal: object
    active: tuple = None


ActiveFacts = getattr(rec, 'ActiveFacts', _ActiveFacts)
PublicFacts = rec.PublicFacts if 'active' in rec.PublicFacts._fields else _PublicFacts

TEAMS = (('blissey', 'starmie', 'skarmory', 'swampert', 'metagross', 'celebi'),
         ('raichu', 'castform', 'snorlax', 'gengar', 'zapdos', 'jirachi'))
MOVES = {'blissey': ('encore', 'splash', 'softboiled', 'protect'), 'raichu': ('splash', 'tackle', 'protect', 'solarbeam'),
         'castform': ('weatherball', 'sunnyday', 'flamethrower', 'thunderbolt')}
TYPES = {'blissey': ['Normal'], 'raichu': ['Electric'], 'castform': ['Normal']}
NAMES = {'blissey': 'Blissey', 'raichu': 'Raichu', 'castform': 'Castform'}


def mon(species, *, volatiles=None, forme=None, types=None, transformed=False, hp=100):
    return {'set': {'species': NAMES[species]}, 'species': f'[Species:{forme or species}]',
            'baseSpecies': f'[Species:{species}]', 'types': types or TYPES[species], 'volatiles': volatiles or {},
            'hp': hp, 'fainted': hp == 0, 'isActive': True, 'transformed': transformed,
            'moveSlots': [{'id': m, 'pp': 5, 'maxpp': 8} for m in MOVES[species]]}


def battle(log, p1, p2):
    return {'log': list(log), 'sides': [{'pokemon': [p1]}, {'pokemon': [p2]}]}


def request(species, enabled=None, *, lock=None):
    if lock:
        moves = [{'move': lock, 'id': lock}]
    else:
        moves = [{'move': m, 'id': m, 'pp': 5, 'maxpp': 8, 'target': 'normal',
                  'disabled': enabled is not None and m not in enabled} for m in MOVES[species]]
    return {'active': [{'moves': moves}], 'side': {'pokemon': []}}


def facts(active_by_observer, refusal=None):
    """{reader: (PublicFacts p1-obs, PublicFacts p2-obs)} with the same ActiveFacts pair for every reader unless
    active_by_observer maps a reader to its own pair-of-pairs."""
    out = {}
    for reader in rec.READERS:
        pairs = active_by_observer[reader] if isinstance(active_by_observer, dict) else active_by_observer
        out[reader] = tuple(PublicFacts(reader, o, (None,) * 6, (None,) * 6, (None,) * 4,
                                        refusal if (refusal and reader in refusal) else None, pairs[o])
                            for o in (0, 1))
    return out


def af(species='blissey', *, forme=None, types=None, encore=0, col=None, vol=(), legal=()):
    t = tuple(types if types is not None else [x.lower() for x in TYPES[species]] + [''])[:2]
    return ActiveFacts(species, t, tuple(vol), encore, tuple(legal),
                       more.encore_column(encore) if col is None else col, t)


def boundary(step, log, b, requests=(None, None), fx=None, dev_legal=((), ()), dev_rows=(True, True)):
    return rec.Boundary('witness', 'probe/base', step, b, requests, ((), ()), TEAMS, dev_rows, (3, 3), dev_legal,
                        fx or {}, None)


START = ['|start', '|switch|p1a: Blissey|Blissey, L80, F|100/100', '|switch|p2a: Raichu|Raichu, L80, M|100/100',
         '|turn|1']
ENCORE = ['|move|p2a: Raichu|Splash|p2a: Raichu', '|move|p1a: Blissey|Encore|p2a: Raichu',
          '|-start|p2a: Raichu|Encore', '|turn|2']


def by(rows, anchor, key=None, observer=None, side=None):
    return [r for r in rows if r['anchor'] == anchor and (key is None or r['key'] == key)
            and (observer is None or r['observer'] == observer) and (side is None or r['side'] == side)]


class EncoreElapsedTests(unittest.TestCase):
    def setUp(self):
        self.t = more.MoreAnchorTracker('probe/base', None)

    def first(self):
        b0 = battle(START, mon('blissey'), mon('raichu'))
        quiet = ((af('blissey'), af('raichu')),) * 2
        return self.t.observe(boundary(0, START, b0, fx=facts(quiet)))

    def encored(self, count_by_reader=None, col_by_reader=None, vol=('encore',)):
        log = START + ENCORE
        b1 = battle(log, mon('blissey'), mon('raichu', volatiles={'encore': {'id': 'encore', 'move': 'splash',
                                                                                'duration': 3}}))
        fx = {}
        for reader in rec.READERS:
            n = (count_by_reader or {}).get(reader, 1)
            c = (col_by_reader or {}).get(reader)
            pair = (af('blissey'), af('raichu', encore=n, col=c, vol=vol))
            fx[reader] = (pair, pair)
        return self.t.observe(boundary(1, log, b1, fx=facts(fx)))

    def test_quiet_boundary_writes_no_rows_and_counts_cells(self):
        self.assertEqual(self.first(), [])
        (summary,) = self.t.finish()
        self.assertEqual(summary['anchor'], 'S-ENCORE.elapsed.zero_checked')
        self.assertEqual((summary['checked'], summary['mismatches'], summary['status']), (2 * 2 * 3 * 3, 0, 'ok'))

    def test_public_elapsed_count_passes_correct_readers(self):
        self.first()
        rows = self.encored()
        carry = by(rows, 'S-ENCORE.elapsed', 'carry', side=1)
        self.assertEqual([r['expected'] for r in carry], [1, 1])
        self.assertTrue(all(r['status'] == 'ok' for r in rows), rows)
        column = by(rows, 'S-ENCORE.elapsed', 'column', side=1)
        self.assertEqual(column[0]['expected'], more.f32(1 / 6))
        self.assertEqual({r['phase'] for r in carry}, {'running'})

    def test_shared_private_duration_fault_is_caught(self):
        # D and W both show the private remaining duration (3) instead of the public elapsed count (1).
        self.first()
        rows = self.encored({'D': 3, 'W': 3}, {'D': more.encore_column(3), 'W': more.encore_column(3)})
        carry = by(rows, 'S-ENCORE.elapsed', 'carry', side=1)
        self.assertTrue(all(r['status'] == 'fail' and r['failing'] == ['D', 'W'] for r in carry), carry)
        column = by(rows, 'S-ENCORE.elapsed', 'column', side=1)
        self.assertTrue(all(r['failing'] == ['D', 'W'] for r in column))

    def test_one_reader_fault_is_caught(self):
        self.first()
        rows = self.encored({'P': 2})
        self.assertEqual({tuple(r['failing']) for r in by(rows, 'S-ENCORE.elapsed', 'carry', side=1)}, {('P',)})

    def test_missing_encore_volatile_is_caught(self):
        self.first()
        rows = self.encored(vol=())
        present = by(rows, 'S-ENCORE.present', side=1)
        self.assertTrue(present and all(r['status'] == 'fail' for r in present))

    def test_count_runs_across_turns_and_resets_after_end(self):
        self.first()
        self.encored()
        log = START + ENCORE + ['|move|p2a: Raichu|Splash|p2a: Raichu', '|turn|3']
        vol = {'encore': {'id': 'encore', 'move': 'splash'}}
        b2 = battle(log, mon('blissey'), mon('raichu', volatiles=vol))
        pair = (af('blissey'), af('raichu', encore=2, vol=('encore',)))
        rows = self.t.observe(boundary(2, log, b2, fx=facts((pair, pair))))
        self.assertEqual({r['expected'] for r in by(rows, 'S-ENCORE.elapsed', 'carry', side=1)}, {2})
        self.assertTrue(all(r['status'] == 'ok' for r in rows), rows)
        log = log + ['|-end|p2a: Raichu|Encore', '|turn|4']
        b3 = battle(log, mon('blissey'), mon('raichu'))
        stale = (af('blissey'), af('raichu', encore=2))
        rows = self.t.observe(boundary(3, log, b3, fx=facts((stale, stale))))
        reset = by(rows, 'S-ENCORE.elapsed', 'carry', side=1)
        self.assertEqual([(r['expected'], r['phase'], r['status']) for r in reset], [(0, 'reset', 'fail')] * 2)

    def test_switch_ends_the_count_without_an_end_line(self):
        self.first()
        self.encored()
        log = START + ENCORE + ['|switch|p2a: Castform|Castform, L80|100/100', '|turn|3']
        b2 = battle(log, mon('blissey'), mon('castform'))
        pair = (af('blissey'), af('castform'))
        rows = self.t.observe(boundary(2, log, b2, fx=facts((pair, pair))))
        self.assertEqual({r['phase'] for r in by(rows, 'S-ENCORE.elapsed')}, {'reset'})
        self.assertTrue(all(r['status'] == 'ok' for r in rows), rows)

    def test_stale_count_on_a_quiet_boundary_is_a_row_and_fails_the_summary(self):
        b0 = battle(START, mon('blissey'), mon('raichu'))
        stale = (af('blissey'), af('raichu', encore=1))
        rows = self.t.observe(boundary(0, START, b0, fx=facts((stale, stale))))
        bad = by(rows, 'S-ENCORE.elapsed', 'carry', side=1)
        self.assertEqual([r['phase'] for r in bad], ['zero_check'] * 2)
        (summary,) = self.t.finish()
        self.assertEqual(summary['status'], 'fail')
        self.assertEqual(summary['by_reader']['D']['mismatches'], 4)   # carry and column, two observers

    def test_simulator_volatile_without_public_start_fails_the_self_check(self):
        b0 = battle(START, mon('blissey'), mon('raichu', volatiles={'encore': {'id': 'encore', 'move': 'splash'}}))
        rows = more.MoreAnchorTracker('probe/base', None, readers=()).observe(boundary(0, START, b0))
        (row,) = [r for r in rows if r['key'] == 'self_check']
        self.assertTrue(row['status'] == 'fail' and row['reason'].startswith(more.SELF_CHECK))

    def test_refused_and_absent_readers_fail_by_name(self):
        b0 = battle(START, mon('blissey'), mon('raichu'))
        quiet = ((af('blissey'), af('raichu')),) * 2
        fx = facts(quiet, refusal={'W': {'reason': 'x', 'first_step': 0}})
        del fx['P']
        rows = self.t.observe(boundary(0, START, b0, fx=fx))
        self.assertTrue(rows and all(set(r['missing']) == {'W', 'P'} for r in rows))

    def test_split_blocks_are_read_from_the_public_line(self):
        lines = ['|split|p2', '|-damage|p2a: Raichu|90/150', '|-damage|p2a: Raichu|60/100', '|turn|2', '']
        self.assertEqual(more.public_lines(lines), ['|-damage|p2a: Raichu|60/100', '|turn|2'])

    def test_log_must_extend_and_steps_must_increase(self):
        self.first()
        with self.assertRaises(ValueError):
            self.t.observe(boundary(0, START, battle(START, mon('blissey'), mon('raichu'))))
        with self.assertRaises(ValueError):
            self.t.observe(boundary(1, ['|other'], battle(['|other'], mon('blissey'), mon('raichu'))))


class EncoreLegalTests(unittest.TestCase):
    def run_case(self, enabled, w_legal, *, vol_move='splash', lock=None):
        t = more.MoreAnchorTracker('probe/base', None)
        log = START + ENCORE
        b1 = battle(log, mon('blissey'), mon('raichu', volatiles={'encore': {'id': 'encore', 'move': vol_move}}))
        req = request('raichu', enabled, lock=lock)
        quiet = ((af('blissey'), af('raichu')),) * 2
        t.observe(boundary(0, START, battle(START, mon('blissey'), mon('raichu')), fx=facts(quiet)))
        fx = {}
        for reader in rec.READERS:
            own = af('raichu', encore=1, vol=('encore',), legal=w_legal if reader != 'D' else ())
            fx[reader] = ((af('blissey'), own), (af('blissey'), own))
        dev = ((), ('move:splash', 'switch:castform'))
        return t.observe(boundary(1, log, b1, requests=(None, req), fx=facts(fx), dev_legal=dev))

    def test_request_moves_pass_matching_readers(self):
        rows = self.run_case({'splash'}, ('move:splash', 'switch:castform'))
        (row,) = by(rows, 'S-ENCORE.legal', 'request_moves')
        self.assertEqual((row['observer'], row['side'], row['expected'], row['status']), (1, 1, ['move:splash'], 'ok'))

    def test_shared_unrestricted_legal_set_is_caught(self):
        rows = self.run_case({'splash'}, ('move:splash', 'move:tackle'))
        (row,) = by(rows, 'S-ENCORE.legal', 'request_moves')
        self.assertEqual(row['failing'], ['W', 'P'])

    def test_request_enabling_other_moves_fails_the_self_check(self):
        rows = self.run_case({'splash', 'tackle'}, ('move:splash', 'move:tackle'))
        self.assertEqual([r['status'] for r in by(rows, 'S-ENCORE.legal', 'self_check')], ['fail'])

    def test_lock_request_skips_the_self_check(self):
        rows = self.run_case(None, ('move:solarbeam',), lock='solarbeam')
        self.assertEqual(by(rows, 'S-ENCORE.legal', 'self_check'), [])
        (row,) = by(rows, 'S-ENCORE.legal', 'request_moves')
        self.assertTrue(row['lock'])
        self.assertEqual(row['expected'], ['move:solarbeam'])


class ForecastTests(unittest.TestCase):
    def run_case(self, readers_types, *, forme='castformsunny', types=('Fire',), species_forme='castform',
                 transformed=False):
        t = more.MoreAnchorTracker('probe/base', None)
        log = START[:2] + ['|switch|p2a: Castform|Castform, L80|100/100', '|turn|1']
        b0 = battle(log, mon('blissey'), mon('castform', forme=forme, types=list(types), transformed=transformed))
        fx = {}
        for reader in rec.READERS:
            tt = readers_types.get(reader, ('fire', ''))
            pair = (af('blissey'), ActiveFacts(species_forme, tt, (), 0, (), 0.0, tt))
            fx[reader] = (pair, pair)
        return t.observe(boundary(0, log, b0, fx=facts(fx)))

    def test_forme_and_types_pass_correct_readers(self):
        rows = self.run_case({})
        forme = by(rows, 'S-FORECAST.forme', side=1)
        self.assertEqual([(r['expected'], r['sim_forme'], r['status']) for r in forme],
                         [('castform', 'castformsunny', 'ok')] * 2)
        types = by(rows, 'S-FORECAST.types', side=1)
        self.assertEqual(len(types), 4)
        self.assertTrue(all(r['expected'] == ['fire', ''] and r['status'] == 'ok' for r in types))

    def test_shared_stale_types_are_caught(self):
        rows = self.run_case({'D': ('normal', ''), 'W': ('normal', '')})
        types = by(rows, 'S-FORECAST.types', side=1)
        self.assertTrue(all(r['failing'] == ['D', 'W'] for r in types), types)

    def test_forme_token_in_primary_is_caught(self):
        rows = self.run_case({}, species_forme='castformsunny')
        self.assertTrue(all(r['status'] == 'fail' for r in by(rows, 'S-FORECAST.forme', side=1)))

    def test_transformed_castform_is_excluded_by_reason(self):
        rows = self.run_case({}, transformed=True)
        forecast = [r for r in rows if r['anchor'].startswith('S-FORECAST')]
        self.assertTrue(forecast and all(r['status'] == 'excluded' and 'Transform' in r['reason'] for r in forecast))

    def test_no_rows_for_other_species(self):
        t = more.MoreAnchorTracker('probe/base', None, readers=())
        rows = t.observe(boundary(0, START, battle(START, mon('blissey'), mon('raichu'))))
        self.assertEqual([r for r in rows if r['anchor'].startswith('S-FORECAST')], [])


class IndependenceTests(unittest.TestCase):
    SOURCE = pathlib.Path(more.__file__).read_text()

    def test_imports_only_the_standard_library_and_the_record_types(self):
        allowed = {'struct'}
        tree = ast.parse(self.SOURCE)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertTrue(all(a.name in allowed for a in node.names), ast.dump(node))
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    self.assertEqual(node.module, 'a2_records')
                else:
                    self.assertIn(node.module, allowed)

    def test_never_reads_a_duration(self):
        tree = ast.parse(self.SOURCE)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                self.assertNotEqual(node.value.strip().lower(), 'duration')
            if isinstance(node, ast.Attribute):
                self.assertNotIn('duration', node.attr.lower())
            if isinstance(node, ast.Name):
                self.assertNotIn('duration', node.id.lower())

    def test_rows_are_canonical_json(self):
        t = more.MoreAnchorTracker('probe/base', None, readers=())
        b0 = battle(START, mon('blissey'), mon('castform', forme='castformrainy', types=['Water']))
        for row in t.observe(boundary(0, START, b0)) + t.finish():
            self.assertEqual(row['schema'], rec.SCHEMA_ANCHOR)
            self.assertIn(row['anchor'], more.ANCHORS)
            rec.canonical_line(row)


class RegistrySourcesTests(unittest.TestCase):
    """gpu_engine/a2_registry_sources.json names an independent expectation for every replay-rule registry field."""
    PATH = ROOT / 'gpu_engine' / 'a2_registry_sources.json'
    PROBES = ROOT / 'gpu_engine' / 'effect_probes'
    BEHAVIOURAL = {'bridge_anchor', 'stage1', 'authored', 'source_index'}

    def setUp(self):
        import json
        self.doc = json.loads(self.PATH.read_text())
        self.fields = {f['field']: f for f in self.doc['fields']}

    def test_schema_and_unique_fields(self):
        self.assertEqual(self.doc['schema'], 'pokezero.a2.registry_sources.v1')
        self.assertEqual(len(self.fields), len(self.doc['fields']))

    def test_covers_the_registry_exactly(self):
        if not (ROOT / 'src' / 'pokezero' / 'replay_rules.py').is_file():
            self.skipTest('the replay-rule registry is not on this branch')
        from pokezero import replay_rules
        self.assertEqual(set(self.fields), set(replay_rules.FIELD_NAMES))
        for spec in replay_rules.FIELDS:
            self.assertEqual(self.fields[spec.name]['scope'], spec.scope, spec.name)

    def test_every_replayed_field_has_a_behavioural_expectation(self):
        for name, entry in self.fields.items():
            kinds = {s['kind'] for s in entry['sources']}
            if entry['scope'] == 'replayed':
                self.assertTrue(kinds & self.BEHAVIOURAL, name)
                if 'bridge_anchor' not in kinds and 'stage1' not in kinds:
                    self.assertTrue(entry.get('no_bridge_anchor'), name)
            elif entry['scope'] == 'engine-only':
                self.assertIn('state_witness', kinds, name)
            else:
                self.assertEqual(entry['scope'], 'unreachable')
                self.assertTrue(entry.get('no_source'), name)

    def test_named_anchors_exist(self):
        for entry in self.fields.values():
            for source in entry['sources']:
                if source.get('module') == 'gpu_engine.a2_anchors_more':
                    self.assertTrue(set(source['anchors']) <= set(more.ANCHORS), source)

    def test_landed_witness_patterns_match_probes(self):
        import fnmatch
        probes = [p.stem for p in self.PROBES.glob('*.json')]
        for entry in self.fields.values():
            for source in entry['sources']:
                if source.get('status') == 'pending':
                    continue
                for pattern in source.get('witnesses', ()):
                    self.assertTrue(fnmatch.filter(probes, pattern), (entry['field'], pattern))


if __name__ == '__main__':
    unittest.main()
