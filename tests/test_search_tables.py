"""Versioned search-table pins and the versioned port of the Gen 3 generator rules.

The default rules must reproduce the pinned port exactly; the 24c80eef rules differ only where that
commit's teams.ts differs (getItem order and the Bulk Up + Substitute Salac rule, Unown's whole
movepool, the Poison checker's Bug waiver)."""
import hashlib
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from pokezero import randbat, search_tables
from pokezero.generator_weights import EXECUTED_PIN, SHOWDOWN_PIN
from pokezero.randbat import (DEFAULT_GEN3_RULES, GEN3_RULES_24C80EEF, GEN3_RULES_F76228A1, Gen3RandbatSource,
                              _enumerate_move_sets, _possible_items, _required_stab_types)

NEW = GEN3_RULES_24C80EEF
OLD = GEN3_RULES_F76228A1
SPECIES = {
    'medicham': {'types': ['Fighting', 'Psychic'], 'baseStats': {'spe': 80, 'spa': 60}},
    'farfetchd': {'types': ['Normal', 'Flying'], 'baseStats': {'spe': 60, 'spa': 58}},
    'shedinja': {'types': ['Bug', 'Ghost'], 'baseStats': {'spe': 40, 'spa': 30}},
    'marowak': {'types': ['Ground'], 'baseStats': {'spe': 45, 'spa': 50}},
    'beedrill': {'types': ['Bug', 'Poison'], 'baseStats': {'spe': 75, 'spa': 45}},
}
MOVES = {
    'sludgebomb': {'type': 'Poison', 'category': 'Special', 'basePower': 90},
    'megahorn': {'type': 'Bug', 'category': 'Physical', 'basePower': 120},
    'earthquake': {'type': 'Ground', 'category': 'Physical', 'basePower': 100},
}


def items(species, rules, *, role='Setup Sweeper', moves=(), physical=0, special=0, status=0, ability='Pure Power'):
    return _possible_items(species=species, role=role, moves=moves, ability=ability,
                           counters={'Physical': physical, 'Special': special, 'Status': status},
                           species_metadata=SPECIES, rules=rules)


class RulesTests(unittest.TestCase):
    def test_default_is_the_pinned_generator_and_unknown_versions_refuse(self):
        self.assertEqual(DEFAULT_GEN3_RULES, OLD)
        with self.assertRaisesRegex(ValueError, 'unknown Gen 3 generator rules'):
            Gen3RandbatSource.from_data({}, rules='master')
        with self.assertRaisesRegex(ValueError, 'unknown Gen 3 generator rules'):
            randbat.load_gen3_randbat_source_cached('/nonexistent', rules='newest')

    def test_bulk_up_substitute_salac_is_pinned_only(self):
        kw = dict(moves=('bulkup', 'substitute', 'brickbreak', 'shadowball'), physical=2, status=2)
        self.assertEqual(items('medicham', OLD, **kw), ('Salac Berry',))
        self.assertEqual(items('medicham', NEW, **kw), ('Leftovers',))

    def test_stick_follows_the_berry_sweeper_rules_after_the_pin(self):
        kw = dict(role='Berry Sweeper', moves=('endure', 'flail', 'swordsdance', 'hiddenpowerflying'), physical=2, status=2)
        self.assertEqual(items('farfetchd', OLD, **kw), ('Stick',))
        self.assertEqual(items('farfetchd', NEW, **kw), ('Salac Berry',))
        plain = dict(moves=('return', 'agility', 'batonpass', 'swordsdance'), physical=1, status=3)
        self.assertEqual(items('farfetchd', OLD, **plain), items('farfetchd', NEW, **plain))

    def test_shedinja_lum_follows_the_choice_band_rules_after_the_pin(self):
        kw = dict(moves=('batonpass', 'hiddenpowerfighting', 'shadowball', 'silverwind'), physical=3, status=1)
        self.assertEqual(items('shedinja', OLD, **kw), ('Lum Berry',))
        self.assertEqual(items('shedinja', NEW, **kw), ('Choice Band',))
        weak = dict(moves=('agility', 'hiddenpowerfighting', 'shadowball', 'toxic'), physical=2, status=2)
        self.assertEqual(items('shedinja', NEW, **weak), ('Lum Berry',))

    def test_unchanged_item_rules_agree(self):
        for kw in (dict(moves=('earthquake', 'rockslide', 'doubleedge', 'firepunch'), physical=4),
                   dict(moves=('swordsdance', 'substitute', 'earthquake', 'rockslide'), physical=2, status=2)):
            self.assertEqual(items('marowak', OLD, **kw), items('marowak', NEW, **kw))
            self.assertEqual(items('medicham', OLD, **kw), items('medicham', NEW, **kw))

    def test_unown_takes_its_whole_movepool_after_the_pin(self):
        pool = ['hiddenpowerfighting', 'hiddenpowerflying', 'hiddenpowerghost', 'hiddenpowerground',
                'hiddenpowerpsychic', 'hiddenpowerrock']
        kw = dict(role='Fast Attacker', species='Unown', abilities=('Levitate',), move_metadata={}, species_metadata={})
        self.assertEqual(sorted(_enumerate_move_sets(pool, rules=NEW, **kw)), sorted((m,) for m in pool))
        self.assertTrue(all(len(combo) == 4 for combo in _enumerate_move_sets(pool, rules=OLD, **kw)))
        short = ['hiddenpowerbug', 'hiddenpowerfighting']
        self.assertEqual(_enumerate_move_sets(short, rules=OLD, **kw), _enumerate_move_sets(short, rules=NEW, **kw))

    def test_poison_enforcement_no_longer_waived_by_a_forced_bug_move(self):
        kw = dict(species='Beedrill', preferred_types=('Bug',), full_movepool=('megahorn', 'sludgebomb', 'earthquake'),
                  move_metadata=MOVES, species_metadata=SPECIES)
        self.assertEqual(_required_stab_types(rules=OLD, **kw), {'Bug'})
        self.assertEqual(_required_stab_types(rules=NEW, **kw), {'Bug', 'Poison'})

    def test_other_rules_cannot_inherit_a_foreign_source_identity(self):
        data = {'marowak': {'level': 83, 'sets': [{'role': 'Wallbreaker', 'movepool': ['earthquake'], 'abilities': ['Rock Head']}]}}
        old = Gen3RandbatSource.from_data(data, move_metadata=MOVES, species_metadata=SPECIES)
        with self.assertRaisesRegex(ValueError, 'metadata must be None'):
            Gen3RandbatSource.from_data(data, metadata=old.metadata, move_metadata=MOVES, species_metadata=SPECIES, rules=NEW)
        with self.assertRaisesRegex(ValueError, 'unknown Gen 3 generator rules'):
            randbat._after_f76228a1('third')

    def test_other_rules_leave_the_default_identity_and_get_their_own(self):
        data = {'marowak': {'level': 83, 'sets': [{'role': 'Wallbreaker', 'movepool': ['earthquake'],
                                                  'abilities': ['Rock Head']}]}}
        default = Gen3RandbatSource.from_data(data, move_metadata=MOVES, species_metadata=SPECIES)
        explicit = Gen3RandbatSource.from_data(data, move_metadata=MOVES, species_metadata=SPECIES, rules=OLD)
        other = Gen3RandbatSource.from_data(data, move_metadata=MOVES, species_metadata=SPECIES, rules=NEW)
        self.assertEqual(default.to_payload(), explicit.to_payload())
        self.assertEqual(default.metadata.source_hash, randbat._payload_hash(data))
        self.assertNotEqual(other.metadata.source_hash, default.metadata.source_hash)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sets.json'
            path.write_text('{}')
            pinned = randbat._source_hash([path])
            self.assertEqual(randbat._source_hash([path], rules=OLD), pinned)
            self.assertNotEqual(randbat._source_hash([path], rules=NEW), pinned)


class PinTests(unittest.TestCase):
    def test_pinned_is_the_training_commit_and_build(self):
        pin = search_tables.search_table_pin(search_tables.DEFAULT_SEARCH_TABLES)
        self.assertEqual((pin.showdown_commit, pin.executed_sha256, pin.rules), (SHOWDOWN_PIN, EXECUTED_PIN, OLD))
        self.assertEqual(search_tables.search_table_pin('sets-24c80eef').rules, NEW)
        self.assertNotEqual(pin.sha256, search_tables.search_table_pin('sets-24c80eef').sha256)
        with self.assertRaisesRegex(ValueError, 'unknown search-table pin'):
            search_tables.search_table_pin('latest')

    def test_every_pin_names_a_bound_self_consistent_pack(self):
        for name, pin in search_tables.SEARCH_TABLE_PINS.items():
            weights = search_tables.pack_payload(name, 'generator_weights')
            model = search_tables.pack_payload(name, 'team_model')
            contexts = search_tables.pack_payload(name, 'p1_contexts')
            self.assertEqual((weights['showdown_commit'], model['showdown_commit'], contexts['showdown_commit']),
                             (pin.showdown_commit,) * 3)
            self.assertEqual(contexts['executed_sha256'], pin.executed_sha256)
            self.assertTrue(weights['complete'])
            self.assertTrue(all(0 < len(row['variant_ids']) <= 64 and set(row['contexts']) == {str(i) for i in range(16)}
                                for row in weights['species'].values()))
        new = search_tables.pack_payload('sets-24c80eef', 'team_model')
        tyranitar = next(b for b in new['bases'] if b['name'] == 'Tyranitar')
        self.assertIn('Farfetch\u2019d', tyranitar['incompatible'])
        with mock.patch.object(search_tables, 'PACK', {'pinned': {'team_model': ('gen3_team_model.json', '0' * 64)}}):
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                search_tables.pack_payload('pinned', 'team_model')
        with mock.patch.object(search_tables, 'PACK', {'sets-24c80eef': search_tables.PACK['pinned']}):
            with self.assertRaisesRegex(ValueError, 'another generator build'):
                search_tables.pack_payload('sets-24c80eef', 'team_model')

    def test_verify_root_checks_files_and_commit_but_not_a_whole_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contents = {search_tables.SETS: b'{"a": 1}', search_tables.GENERATOR: b'ts', search_tables.BUILT_GENERATOR: b'js'}
            for relative, data in contents.items():
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                (root / relative).write_bytes(data)
            sha = {k: hashlib.sha256(v).hexdigest() for k, v in contents.items()}
            pin = search_tables.SearchTablePin('test', 'c' * 40, NEW, sha[search_tables.SETS], sha[search_tables.GENERATOR],
                                               sha[search_tables.BUILT_GENERATOR], 'e' * 64, 'f' * 16, '0' * 64)
            with mock.patch.object(search_tables, 'SEARCH_TABLE_PINS', {'test': pin}):
                # Three matching files alone pass the file check, but a bare directory is never a loadable checkout.
                self.assertIs(search_tables.verify_root('test', root), pin)
                with self.assertRaises(search_tables.SearchTableError):
                    search_tables.load_source('test', root, cache_dir=root / 'cache')
                (root / '.git').mkdir()
                with mock.patch.object(search_tables, '_run_bounded', return_value=(0, b'd' * 40 + b'\n')):
                    with self.assertRaisesRegex(ValueError, 'is not commit'):
                        search_tables.verify_root('test', root)
                (root / '.git').rmdir()
                (root / search_tables.GENERATOR).write_bytes(b'ts2')
                with self.assertRaisesRegex(ValueError, 'teams.ts differs'):
                    search_tables.verify_root('test', root)
                (root / search_tables.GENERATOR).unlink()
                with self.assertRaisesRegex(ValueError, 'missing'):
                    search_tables.verify_root('test', root)
            for bad in (root / 'absent', None, 3):
                with self.assertRaises(search_tables.SearchTableError):
                    search_tables.verify_root('pinned', bad)

    def test_names_and_kinds_refuse_without_native_exceptions(self):
        for name in ('latest', None, ['pinned'], {'a': 1}, 3):
            with self.assertRaises(search_tables.SearchTableError):
                search_tables.search_table_pin(name)
        for kind in ('weights', None, ['team_model'], {}):
            with self.assertRaises(search_tables.SearchTableError):
                search_tables.pack_payload('pinned', kind)


MALFORMED = {
    'empty object': b'{}', 'null': b'null', 'list': b'[]', 'truncated': b'{"schema": "gen3-joint',
    'not utf-8': b'\xff\xfe{}', 'nan': b'{"sha256": NaN}', 'infinity': b'{"sha256": "x", "slots": Infinity}',
    'huge integer': b'{"sha256": "x", "slots": 1' + b'0' * 500 + b'}', 'huge float': b'{"slots": 1e400}',
    'deep nesting': b'[' * 100000 + b']' * 100000, 'shallow but too deep': b'{"a":' * 10 + b'1' + b'}' * 10,
    'duplicate key': b'{"sha256": "a", "sha256": "b"}', 'duplicate after nan': b'{"slots": NaN, "slots": 6}',
    'unsigned': b'{"schema": "gen3-joint-team-model-v1"}', 'too large': b' ' * (5 * 1024 * 1024) + b'{}',
}


class FilesystemFailureTests(unittest.TestCase):
    def test_filesystem_and_subprocess_failures_are_the_modules_refusal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contents = {search_tables.SETS: b'{}', search_tables.GENERATOR: b'ts', search_tables.BUILT_GENERATOR: b'js'}
            for relative, data in contents.items():
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                (root / relative).write_bytes(data)
            sha = {k: hashlib.sha256(v).hexdigest() for k, v in contents.items()}
            pin = search_tables.SearchTablePin('test', 'c' * 40, NEW, sha[search_tables.SETS], sha[search_tables.GENERATOR],
                                               sha[search_tables.BUILT_GENERATOR], 'e' * 64, 'f' * 16, '0' * 64)
            with mock.patch.object(search_tables, 'SEARCH_TABLE_PINS', {'test': pin}):
                self.assertIs(search_tables.verify_root('test', root), pin)
                # Each filesystem probe in turn, including the .git probe reached only after the files verify.
                for method in ('is_dir', 'is_file', 'exists'):
                    for kind in (PermissionError, OSError):
                        with self.subTest(method=method, error=kind.__name__), \
                                mock.patch.object(Path, method, side_effect=kind('denied')):
                            with self.assertRaises(search_tables.SearchTableError):
                                search_tables.verify_root('test', root)
                (root / '.git').mkdir()
                with mock.patch.object(search_tables.subprocess, 'Popen', side_effect=PermissionError('denied')):
                    with self.assertRaises(search_tables.SearchTableError):
                        search_tables.verify_root('test', root)
            with mock.patch.object(search_tables.Path, 'resolve', side_effect=PermissionError('denied')):
                with self.assertRaises(search_tables.SearchTableError):
                    search_tables.verify_root('pinned', root)
            with mock.patch.object(search_tables.subprocess, 'Popen', side_effect=OSError('no node')):
                with self.assertRaisesRegex(search_tables.SearchTableError, 'executed generator build'):
                    search_tables.executed_digest(root)
            for stdout in (b'["not", "a", "digest"]', b'"' + b'g' * 64 + b'"', b'not json'):
                with mock.patch.object(search_tables, '_run_bounded', return_value=(0, stdout)):
                    with self.assertRaises(search_tables.SearchTableError):
                        search_tables.executed_digest(root)
            with mock.patch.object(search_tables, '_read_bytes', side_effect=MemoryError()):
                with self.assertRaises(search_tables.SearchTableError):
                    search_tables.pack_payload('pinned', 'team_model')

    def test_verification_subprocess_output_is_bounded_at_the_pipe(self):
        run = search_tables._run_bounded
        self.assertEqual(run([sys.executable, '-c', 'print(123)'], what='t', timeout=60), (0, b'123\n'))
        for stream in ('stdout', 'stderr'):
            flood = f'import sys; sys.{stream}.write("x" * (8 << 20)); sys.{stream}.flush()'
            with self.subTest(stream=stream), self.assertRaisesRegex(search_tables.SearchTableError, 'output exceeds'):
                run([sys.executable, '-c', flood], what='t', timeout=60)
        with self.assertRaisesRegex(search_tables.SearchTableError, 'timed out'):
            run([sys.executable, '-c', 'import time; time.sleep(30)'], what='t', timeout=.5)
        with self.assertRaisesRegex(search_tables.SearchTableError, 'cannot start'):
            run(['/nonexistent/binary'], what='t', timeout=5)

    def test_bounded_runner_cleans_up_every_exit_and_keeps_one_deadline(self):
        real_popen = search_tables.subprocess.Popen   # captured before any patch replaces it
        started = []
        def popen(*args, **kwargs):
            started.append(real_popen(*args, **kwargs)); return started[-1]
        sleeper = [sys.executable, '-c', 'import time; time.sleep(30)']
        for failure in ('construct', 'register', 'select', 'close'):
            with self.subTest(failure=failure), mock.patch.object(search_tables.subprocess, 'Popen', side_effect=popen):
                if failure == 'construct':
                    patch = mock.patch.object(search_tables.selectors, 'DefaultSelector', side_effect=RuntimeError('no selector'))
                else:
                    broken = mock.MagicMock()
                    getattr(broken, failure).side_effect = OSError('broken selector')
                    broken.get_map.return_value = {1: None}
                    if failure == 'close':
                        broken.select.side_effect = search_tables._refuse('t: timed out')
                    patch = mock.patch.object(search_tables.selectors, 'DefaultSelector', return_value=broken)
                with patch, self.assertRaises(search_tables.SearchTableError):
                    search_tables._run_bounded(sleeper, what='t', timeout=30)
                child = started[-1]
                self.assertIsNotNone(child.returncode)
                self.assertTrue(child.stdout.closed and child.stderr.closed)
        # A child that closes both streams and stays alive is refused at the whole-call deadline, not later.
        quiet = [sys.executable, '-c', 'import os, time; os.close(1); os.close(2); time.sleep(30)']
        with mock.patch.object(search_tables.subprocess, 'Popen', side_effect=popen):
            began = time.monotonic()
            with self.assertRaisesRegex(search_tables.SearchTableError, 'timed out'):
                search_tables._run_bounded(quiet, what='t', timeout=1.)
            self.assertLess(time.monotonic() - began, 3.)
            self.assertIsNotNone(started[-1].returncode)
            self.assertTrue(started[-1].stdout.closed and started[-1].stderr.closed)
        interrupted = mock.MagicMock()
        interrupted.get_map.return_value = {1: None}
        interrupted.select.side_effect = KeyboardInterrupt
        with mock.patch.object(search_tables.subprocess, 'Popen', side_effect=popen), \
                mock.patch.object(search_tables.selectors, 'DefaultSelector', return_value=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                search_tables._run_bounded(sleeper, what='t', timeout=30)
            self.assertIsNotNone(started[-1].returncode)
            self.assertTrue(started[-1].stdout.closed and started[-1].stderr.closed)

    def test_load_source_refuses_a_build_other_than_the_pins(self):
        pin = search_tables.SEARCH_TABLE_PINS['pinned']
        with mock.patch.object(search_tables, 'verify_root', return_value=pin), \
                mock.patch.object(search_tables, 'executed_digest', return_value='0' * 64), \
                mock.patch.object(search_tables.Gen3RandbatSource, 'from_showdown_root') as load:
            with tempfile.TemporaryDirectory() as directory, \
                    self.assertRaisesRegex(search_tables.SearchTableError, 'executed generator build differs'):
                search_tables.load_source('pinned', directory)
            load.assert_not_called()


class MalformedPackTests(unittest.TestCase):
    def test_every_malformed_table_is_refused_by_the_module(self):
        with tempfile.TemporaryDirectory() as directory:
            for kind in search_tables.KINDS:
                for label, data in MALFORMED.items():
                    with self.subTest(kind=kind, case=label):
                        path = Path(directory) / 'table.json'
                        path.write_bytes(data)
                        with mock.patch.object(search_tables, 'DATA', Path(directory)), \
                                mock.patch.object(search_tables, 'PACK', {'pinned': {kind: ('table.json', 'x')}}):
                            with self.assertRaises(search_tables.SearchTableError):
                                search_tables.pack_payload('pinned', kind)
            with mock.patch.object(search_tables, 'DATA', Path(directory) / 'missing'):
                with self.assertRaisesRegex(search_tables.SearchTableError, 'unreadable'):
                    search_tables.pack_payload('pinned', 'team_model')

    def test_validly_signed_context_counts_of_the_wrong_shape_are_refused(self):
        import json as _json
        base = _json.loads((search_tables.DATA / 'set_posterior_p1_contexts.json').read_text()); base.pop('sha256')
        cases = {'extra field': dict(base, extra=1), 'contexts 15': dict(base, contexts=15),
                 'short row': dict(base, counts={'altaria': [1] * 15}), 'negative': dict(base, counts={'altaria': [-1] + [1] * 15}),
                 'zero row': dict(base, counts={'altaria': [0] * 16}), 'bool count': dict(base, counts={'altaria': [True] * 16}),
                 'no seeds': dict(base, seeds=[]), 'zero sets': dict(base, sets=0), 'wrong schema': dict(base, schema='x'),
                 'float contexts': dict(base, contexts=16.0), 'note not text': dict(base, note=3), 'empty note': dict(base, note=' '),
                 'duplicate seeds': dict(base, seeds=['a', 'a']), 'empty seed': dict(base, seeds=['']),
                 'sets not six per team': dict(base, sets=base['sets'] + 1), 'empty species key': dict(base, counts={'': [1] * 16})}
        with tempfile.TemporaryDirectory() as directory:
            for label, payload in cases.items():
                digest = hashlib.sha256(_json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                (Path(directory) / 'table.json').write_text(_json.dumps({**payload, 'sha256': digest}))
                with self.subTest(label), mock.patch.object(search_tables, 'DATA', Path(directory)), \
                        mock.patch.object(search_tables, 'PACK', {'pinned': {'p1_contexts': ('table.json', digest)}}):
                    with self.assertRaises(search_tables.SearchTableError):
                        search_tables.pack_payload('pinned', 'p1_contexts')

    def test_a_validly_signed_table_of_the_wrong_shape_is_refused(self):
        import json as _json
        with tempfile.TemporaryDirectory() as directory:
            for payload in ({'schema': 'gen3-joint-team-model-v1', 'showdown_commit': SHOWDOWN_PIN, 'executed_sha256': EXECUTED_PIN,
                             'slots': 6, 'types': [], 'bases': []},
                            {'schema': 'gen3-joint-team-model-v1', 'showdown_commit': SHOWDOWN_PIN, 'executed_sha256': EXECUTED_PIN,
                             'slots': 6, 'types': ['Fire'], 'bases': [{'name': 'x', 'incompatible': 'y'}]}):
                digest = hashlib.sha256(_json.dumps(payload, separators=(',', ':')).encode()).hexdigest()
                (Path(directory) / 'table.json').write_text(_json.dumps({**payload, 'sha256': digest}))
                with mock.patch.object(search_tables, 'DATA', Path(directory)), \
                        mock.patch.object(search_tables, 'PACK', {'pinned': {'team_model': ('table.json', digest)}}):
                    with self.assertRaises(search_tables.SearchTableError):
                        search_tables.pack_payload('pinned', 'team_model')


ROOT = os.environ.get('POKEZERO_SHOWDOWN_ROOT')


@unittest.skipUnless(ROOT, 'needs a built Showdown checkout at the default pin (POKEZERO_SHOWDOWN_ROOT)')
class PinnedCheckoutTests(unittest.TestCase):
    """The real pinned checkout: the published identity with the cache bypassed, reused, and shared across rules."""

    def test_published_default_identity_with_and_without_cache(self):
        published = json.loads((search_tables.DATA / 'gen3_generator_weights.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            fresh = Gen3RandbatSource.from_showdown_root(ROOT, use_cache=False)
            self.assertEqual(fresh.metadata.source_hash, published['source_hash'])
            self.assertEqual(manifest_sha256(fresh), published['variant_manifest_sha256'])
            built = Gen3RandbatSource.from_showdown_root(ROOT, cache_dir=directory)
            cached = Gen3RandbatSource.from_showdown_root(ROOT, cache_dir=directory)
            self.assertEqual(len(list(Path(directory).glob('gen3randbat-*.json'))), 1)
            self.assertEqual(built.to_payload(), fresh.to_payload())
            self.assertEqual(cached.to_payload(), fresh.to_payload())
            source = search_tables.load_source('pinned', ROOT, cache_dir=directory)
            self.assertEqual(source.to_payload(), fresh.to_payload())

    def test_executed_build_is_the_offline_compilers_and_an_inherited_generator_change_is_refused(self):
        self.assertEqual(search_tables.executed_digest(ROOT), EXECUTED_PIN)
        import shutil
        with tempfile.TemporaryDirectory() as directory:
            copy = Path(directory) / 'showdown'
            for relative in ('dist', 'data/random-battles/gen3'):
                shutil.copytree(Path(ROOT) / relative, copy / relative, symlinks=True)
            (copy / 'node_modules').symlink_to(Path(ROOT).resolve() / 'node_modules')
            for name in ('package.json', 'package-lock.json'):
                if (Path(ROOT) / name).exists():
                    shutil.copy2(Path(ROOT) / name, copy / name)
            self.assertIs(search_tables.verify_root('pinned', copy), search_tables.SEARCH_TABLE_PINS['pinned'])
            self.assertEqual(search_tables.executed_digest(copy), EXECUTED_PIN)
            inherited = copy / 'dist/data/random-battles/gen4/teams.js'
            inherited.write_bytes(inherited.read_bytes() + b'\n// changed\n')
            self.assertNotEqual(search_tables.executed_digest(copy), EXECUTED_PIN)
            with self.assertRaisesRegex(search_tables.SearchTableError, 'executed generator build differs'):
                search_tables.load_source('pinned', copy, cache_dir=Path(directory) / 'cache')

    def test_both_rules_versions_share_one_cache_directory_without_crossing(self):
        with tempfile.TemporaryDirectory() as directory:
            default = Gen3RandbatSource.from_showdown_root(ROOT, cache_dir=directory)
            other = Gen3RandbatSource.from_showdown_root(ROOT, cache_dir=directory, rules=NEW)
            files = sorted(Path(directory).glob('gen3randbat-*.json'))
            self.assertEqual(len(files), 2)
            self.assertNotEqual(default.metadata.source_hash, other.metadata.source_hash)
            again = Gen3RandbatSource.from_showdown_root(ROOT, cache_dir=directory)
            self.assertEqual(again.to_payload(), default.to_payload())
            # A cache file copied to another identity's name is rebuilt, not trusted by its name.
            target = Path(directory) / f'gen3randbat-{other.metadata.source_hash}.json'
            target.write_bytes((Path(directory) / f'gen3randbat-{default.metadata.source_hash}.json').read_bytes())
            rebuilt = Gen3RandbatSource.from_showdown_root(ROOT, cache_dir=directory, rules=NEW)
            self.assertEqual(rebuilt.to_payload(), other.to_payload())
            with self.assertRaisesRegex(search_tables.SearchTableError, 'differs from the pinned file'):
                search_tables.load_source('sets-24c80eef', ROOT, cache_dir=directory)


def manifest_sha256(source):
    from pokezero.generator_weights import source_manifest
    text = json.dumps(source_manifest(source), ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(text.encode()).hexdigest()


if __name__ == '__main__':
    unittest.main()
