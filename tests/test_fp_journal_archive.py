"""Small synthetic archive-contract tests; no runtime or model dependency."""
import ast
import inspect
import io
import json
from unittest import mock
from pathlib import Path
import tempfile
import unittest

from gpu_engine import fp_journal_archive as archive


class JournalArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.game = {"seed": 102, "pokezero_decisions": 2,
                     "opponent_moves": [
                         {"round": 0, "seat": "p2", "choice": "move tackle", "action": 0,
                          "request_sha256": "123456789abc"},
                         {"round": 2, "seat": "p2", "choice": "switch 2", "action": 4,
                          "request_sha256": "abcdef123456"}],
                     "opponent_moves_recorded": 2, "winner": "fixture", "capped": False}
        game_path = root / "game.json"
        game_path.write_text(json.dumps(self.game))
        telemetry = root / "actions.jsonl"
        telemetry.write_text('\n'.join(json.dumps(x) for x in [
            {"owner": "p1", "decision_index": 0, "played_action_index": 1, "turn": 1},
            {"owner": "p1", "decision_index": 1, "played_action_index": 2, "turn": 2}])+'\n')
        config = {"format_id": "gen3randombattle"}
        self.row = {"schema": archive.SCHEMA, "game_id": "fixture:0", "split": "train",
                    "journal_path": str(game_path), "game_pointer": "",
                    "journal_file_sha256": archive.file_sha256(game_path),
                    "battle_seed": 102, "fp_seed": 202, "fp_seat": "p2", "own_seat": "p1",
                    "decision_count": 2, "own_decision_count": 2,
                    "telemetry_path": str(telemetry), "telemetry_sha256": archive.file_sha256(telemetry),
                    "base_config": config, "base_config_sha256": archive.canonical_sha256(config),
                    "replay_refs": [], "status": "COMPLETE"}

    def test_exact_addresses_and_pre_action_round(self):
        decisions = list(archive.iter_decisions(self.row))
        self.assertEqual([d['json_pointer'] for d in decisions],
                         ['/opponent_moves/0', '/opponent_moves/1'])
        self.assertEqual(decisions[1]['state_ref']['before_round'], 2)
        self.assertEqual(decisions[0]['request_sha256'], '123456789abc')
        self.assertNotIn('observation', decisions[0])

    def test_bundle_explicitly_requires_replay(self):
        bundle = archive.load_replay_bundle(self.row)
        self.assertEqual(bundle['fidelity'], 'unverified_requires_full_replay')
        self.assertEqual([x['action'] for x in bundle['own_actions']], [1, 2])

    def test_complete_bundle_contract(self):
        bundle = archive.load_replay_bundle(self.row)
        self.assertEqual(set(bundle), {'manifest', 'game', 'base_config', 'opponent_moves',
                                      'own_actions', 'evidence', 'fidelity'})
        for key in ['manifest', 'game', 'base_config', 'evidence']:
            self.assertIsInstance(bundle[key], dict)
        self.assertEqual([e['round'] for e in bundle['opponent_moves']], [0, 2])
        self.assertEqual([e['decision_index'] for e in bundle['own_actions']], [0, 1])
        for entry in bundle['opponent_moves']:
            self.assertIs(entry['eligible'], True)
            self.assertEqual(entry['label_provenance'], 'captured_submission')
            self.assertIn('reason', entry)
        self.assertEqual(bundle['evidence']['terminal'], 'legacy_winner_requires_replay')

    def _save_game(self):
        path = Path(self.row['journal_path'])
        path.write_text(json.dumps(self.game))
        self.row['journal_file_sha256'] = archive.file_sha256(path)

    def test_fillers_are_replay_only_and_keep_original_addresses(self):
        self.game['opponent_moves'][0].update(tag='fill', reason='slp')
        self.game['opponent_moves'][1].update(tag='chosen', reason='replacement')
        self._save_game()
        bundle = archive.load_replay_bundle(self.row)
        self.assertFalse(bundle['opponent_moves'][0]['eligible'])
        self.assertEqual(bundle['opponent_moves'][0]['label_provenance'], 'replay_filler')
        labels = list(archive.iter_decisions(self.row))
        self.assertEqual(len(labels), 1)
        self.assertEqual(labels[0]['json_pointer'], '/opponent_moves/1')
        self.assertEqual(labels[0]['tag'], 'chosen')
        self.assertEqual(labels[0]['reason'], 'replacement')
        self.assertEqual(labels[0]['state_ref']['before_round'], 2)

    def test_excluded_games_cannot_yield_labels(self):
        row = dict(self.row, split='excluded')
        self.assertEqual(list(archive.iter_decisions(row)), [])
        self.assertFalse(any(entry['eligible'] for entry in archive.load_replay_bundle(row)['opponent_moves']))

    def test_declared_provenance_cannot_be_promoted(self):
        for change in [{'eligible': False, 'label_provenance': 'replay_filler'},
                       {'label_provenance': 'unknown'}, {'eligible': False},
                       {'eligible': 1}, {'reason': 'guessed'},
                       {'tag': 'fill', 'reason': 'slp', 'eligible': True},
                       {'tag': 'chosen', 'reason': 'move', 'label_provenance': 'captured_submission'}]:
            original = json.loads(json.dumps(self.game))
            self.game['opponent_moves'][0].update(change); self._save_game()
            for consume in [archive.load_replay_bundle, lambda row: list(archive.iter_decisions(row))]:
                with self.subTest(change=change, consume=consume):
                    with self.assertRaises(archive.ArchiveError) as caught:consume(self.row)
                    self.assertEqual(caught.exception.code, 'conflicting_label_provenance')
            self.game = original
        self._save_game()

    def test_matching_declared_provenance_is_preserved(self):
        self.game['opponent_moves'][0].update(eligible=True, label_provenance='captured_submission')
        self.game['opponent_moves'][1].update(tag='fill', reason='slp', eligible=False,
                                             label_provenance='replay_filler')
        self._save_game()
        bundle = archive.load_replay_bundle(self.row)
        self.assertFalse(bundle['opponent_moves'][1]['eligible'])
        self.assertEqual(len(list(archive.iter_decisions(self.row))), 1)

    def test_rebuild_presence_must_validate_through_both_apis(self):
        path = Path(self.row['journal_path'])
        for declaration in [{}, False, None, [], {'schema': 'unknown'},
                            {'schema': 'v2s-fp-journal-rebuild.v1', 'source_run': 'fixture',
                             'entries': 2, 'chosen': 2, 'fill': 0}]:
            path.write_text(json.dumps({'source_game': self.game, 'journal_rebuild': declaration}))
            row = dict(self.row, game_pointer='/source_game', journal_file_sha256=archive.file_sha256(path))
            for consume in [archive.load_replay_bundle, lambda r: list(archive.iter_decisions(r))]:
                with self.subTest(declaration=declaration, consume=consume):
                    with self.assertRaises(archive.ArchiveError) as caught:consume(row)
                    self.assertEqual(caught.exception.code, 'invalid_rebuild_declaration')

    def test_valid_rebuild_declaration_retains_only_chosen_labels(self):
        self.game['opponent_moves'][0].update(tag='chosen', reason='move')
        self.game['opponent_moves'][1].update(tag='fill', reason='slp')
        declaration = {'schema': 'v2s-fp-journal-rebuild.v1', 'source_run': 'fixture',
                       'entries': 2, 'chosen': 1, 'fill': 1}
        path = Path(self.row['journal_path'])
        path.write_text(json.dumps({'source_game': self.game, 'journal_rebuild': declaration}))
        self.row.update(game_pointer='/source_game', journal_file_sha256=archive.file_sha256(path))
        self.assertEqual([e['eligible'] for e in archive.load_replay_bundle(self.row)['opponent_moves']], [True, False])
        self.assertEqual(len(list(archive.iter_decisions(self.row))), 1)

    def test_error_taxonomy_covers_literal_raises(self):
        for node in ast.walk(ast.parse(inspect.getsource(archive))):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != 'ArchiveError':continue
            code = next((k.value.value for k in node.keywords if k.arg == 'code'), None)
            if code is None and node.args and isinstance(node.args[0], ast.Constant):
                code = archive.re.sub(r'[^a-z0-9]+', '_', node.args[0].value.lower()).strip('_')
            if code:self.assertIn(code, archive.ERROR_CODES)
        with self.assertRaises(archive.ArchiveError) as caught:archive.read_json(Path(self.tmp.name)/'absent')
        self.assertEqual(caught.exception.code, 'io_error')
        with self.assertRaises(archive.ArchiveError) as caught:archive._object(b'{')
        self.assertEqual(caught.exception.code, 'invalid_json')

    def test_unknown_provenance_refused(self):
        for change in [{'tag': 'guess'}, {'tag': None}, {'tag': 'chosen'},
                       {'request_sha256': None}, {'tag': 'fill', 'reason': ''}]:
            with self.subTest(change=change):
                game = json.loads(json.dumps(self.game))
                game['opponent_moves'][0].update(change)
                with self.assertRaisesRegex(archive.ArchiveError, 'provenance'):
                    archive.validate_journal(game, 'p2')

    def test_embedded_legacy_game(self):
        path = Path(self.row['journal_path'])
        path.write_text(json.dumps({'source_game': self.game}))
        self.row.update(game_pointer='/source_game', journal_file_sha256=archive.file_sha256(path))
        self.assertEqual(next(archive.iter_decisions(self.row))['json_pointer'],
                         '/source_game/opponent_moves/0')

    def test_changed_game_is_refused(self):
        Path(self.row['journal_path']).write_text('{}')
        with self.assertRaisesRegex(archive.ArchiveError, 'changed'):
            list(archive.iter_decisions(self.row))

    def test_missing_actions_never_inferred(self):
        self.row['telemetry_path'] = None
        with self.assertRaisesRegex(archive.ArchiveError, 'missing own actions'):
            archive.load_replay_bundle(self.row)

    def test_action_gap_refused(self):
        path = Path(self.row['telemetry_path'])
        path.write_text(json.dumps({'owner': 'p1', 'decision_index': 1, 'played_action_index': 0})+'\n')
        self.row['telemetry_sha256'] = archive.file_sha256(path)
        with self.assertRaisesRegex(archive.ArchiveError, 'incomplete'):
            archive.load_replay_bundle(self.row)

    def test_trapped_switch_uses_recorded_successful_move(self):
        path = Path(self.row['telemetry_path'])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]['played_action_index'] = 5
        retry = {'schema': 'v2f.trapped-switch.v1', 'decision_index': 0,
                 'played_action_index': 2, 'attempted_action_index': 5}
        path.write_text('\n'.join(json.dumps(x) for x in [rows[0], retry, rows[1]])+'\n')
        self.row['telemetry_sha256'] = archive.file_sha256(path)
        actions = archive.load_own_actions(self.row)
        self.assertEqual([x['action'] for x in actions], [2, 2])
        self.assertEqual(actions[0]['attempted_action_index'], 5)
        self.assertTrue(actions[0]['trapped_retry'])
        self.assertEqual(actions[0]['correction_line'], 2)

    def test_invalid_trapped_corrections_refused(self):
        path = Path(self.row['telemetry_path'])
        first = {'owner': 'p1', 'decision_index': 0, 'played_action_index': 5}
        retry = {'schema': 'v2f.trapped-switch.v1', 'decision_index': 0,
                 'played_action_index': 2, 'attempted_action_index': 5}
        for entries in [[retry], [first, dict(retry, attempted_action_index=4)],
                        [first, dict(retry, played_action_index=4)],
                        [first, dict(retry, decision_index=1)], [first, retry, retry],
                        [dict(first, played_action_index=0), retry]]:
            with self.subTest(entries=entries):
                path.write_text('\n'.join(json.dumps(x) for x in entries)+'\n')
                self.row['telemetry_sha256'] = archive.file_sha256(path)
                with self.assertRaisesRegex(archive.ArchiveError, 'trapped correction'):
                    archive.load_own_actions(self.row)

    def test_malformed_correction_never_keeps_rejected_switch(self):
        path = Path(self.row['telemetry_path'])
        first = {'owner': 'p1', 'decision_index': 0, 'played_action_index': 5}
        last = {'owner': 'p1', 'decision_index': 1, 'played_action_index': 1}
        for action in [None, '2', False, 'missing']:
            retry = {'schema': 'v2f.trapped-switch.v1', 'decision_index': 0}
            if action != 'missing':retry['played_action_index'] = action
            path.write_text('\n'.join(json.dumps(x) for x in [first, retry, last])+'\n')
            self.row['telemetry_sha256'] = archive.file_sha256(path)
            with self.assertRaisesRegex(archive.ArchiveError, 'trapped correction'):
                archive.load_own_actions(self.row)

    def test_an_unacknowledged_row_is_never_read_as_an_own_action(self):
        path = Path(self.row['telemetry_path'])
        first = {'owner': 'p1', 'decision_index': 0, 'played_action_index': 1, 'turn': 1}
        last = {'owner': 'p1', 'decision_index': 1, 'played_action_index': 2, 'turn': 2}
        # depthn_live_actor marks a row whose choice was never acknowledged: 'abandoned' (not sent, or a sent
        # maybe-trapped switch the server refused, e.g. played_action_index 4) or 'closed' (the game ended first)
        for marked in [dict(first, played_action_index=4, acknowledgement='abandoned'),
                       dict(last, acknowledgement='closed'), dict(last, owner='p2', acknowledgement='closed')]:
            with self.subTest(marked=marked):
                entries = [marked, last] if marked['decision_index'] == 0 else [first, marked]
                path.write_text('\n'.join(json.dumps(x) for x in entries)+'\n')
                self.row['telemetry_sha256'] = archive.file_sha256(path)
                with self.assertRaises(archive.ArchiveError) as refused:
                    archive.load_own_actions(self.row)
                self.assertEqual(refused.exception.code, 'unacknowledged_own_action')
        path.write_text('\n'.join(json.dumps(x) for x in [first, last])+'\n')   # unmarked rows: unchanged
        self.row['telemetry_sha256'] = archive.file_sha256(path)
        self.assertEqual([x['action'] for x in archive.load_own_actions(self.row)], [1, 2])

    def test_source_counts_seats_and_completion_are_checked(self):
        for change in [{'pokezero_decisions': 1}, {'pokezero_decision_players': ['p2', 'p2']},
                       {'capped': True}, {'error': 'crash'}, {'status': 'TIMEOUT'},
                       {'winner': None}, {'terminal_witness': {'status': 'UNKNOWN'}}]:
            with self.subTest(change=change):
                original = dict(self.game)
                self.game.update(change); self._save_game()
                with self.assertRaises(archive.ArchiveError):archive.load_replay_bundle(self.row)
                self.game = original
        self._save_game()
        with self.assertRaisesRegex(archive.ArchiveError, 'complementary'):
            archive.load_replay_bundle(dict(self.row, own_seat='p2'))

    def test_outer_legacy_failure_is_not_discarded(self):
        path = Path(self.row['journal_path'])
        path.write_text(json.dumps({'source_game': self.game, 'status': 'CRASHED'}))
        self.row.update(game_pointer='/source_game', journal_file_sha256=archive.file_sha256(path))
        with self.assertRaisesRegex(archive.ArchiveError, 'completion'):
            archive.load_replay_bundle(self.row)

    def test_journal_parses_the_single_hashed_snapshot(self):
        data = Path(self.row['journal_path']).read_bytes()
        with mock.patch.object(Path, 'open', return_value=io.BytesIO(data)) as opened:
            self.assertEqual(archive.game_document(self.row)['seed'], 102)
            self.assertEqual(opened.call_count, 1)
        changed = data.replace(b'tackle', b'splash')
        with mock.patch.object(Path, 'open', return_value=io.BytesIO(changed)):
            with self.assertRaisesRegex(archive.ArchiveError, 'changed'):
                archive.game_document(self.row)

    def test_telemetry_uses_one_verified_open(self):
        data = Path(self.row['telemetry_path']).read_bytes()
        with mock.patch.object(Path, 'open', return_value=io.BytesIO(data)) as opened:
            archive.load_own_actions(self.row)
            self.assertEqual(opened.call_count, 1)

    def test_manifest_snapshot_does_not_change_between_yields(self):
        path = Path(self.tmp.name) / 'manifest.jsonl'
        other = dict(self.row, game_id='fixture:1', battle_seed=103, fp_seed=203,
                     split='validation', journal_file_sha256='f'*64)
        path.write_text(json.dumps(self.row)+'\n'+json.dumps(other)+'\n')
        iterator = archive.load_manifest(path)
        self.assertEqual(next(iterator)['split'], 'train')
        other['battle_seed'] = self.row['battle_seed']
        path.write_text(json.dumps(self.row)+'\n'+json.dumps(other)+'\n')
        self.assertEqual(next(iterator)['battle_seed'], 103)
        with self.assertRaises(StopIteration):next(iterator)

    def test_manifest_identity_content_and_pinning(self):
        path = Path(self.tmp.name) / 'manifest.jsonl'
        for other, cause in [(dict(self.row), 'duplicate game'),
                             (dict(self.row, game_id='fixture:1'), 'duplicate eligible')]:
            path.write_text(json.dumps(self.row)+'\n'+json.dumps(other)+'\n')
            with self.assertRaisesRegex(archive.ArchiveError, cause):list(archive.load_manifest(path))
        path.write_text(json.dumps(self.row)+'\n')
        with self.assertRaisesRegex(archive.ArchiveError, 'changed'):
            list(archive.load_manifest(path, expected_sha256='0'*64))
        path.write_text(json.dumps({'schema': archive.SCHEMA, 'split': 'train'})+'\n')
        with self.assertRaisesRegex(archive.ArchiveError, 'identity'):list(archive.load_manifest(path))

    def test_bounded_invalid_inputs_have_error_codes(self):
        path = Path(self.row['journal_path'])
        for blob in [b'[]', b'{', b'\xff', b'{"opponent_moves": [null]}']:
            path.write_bytes(blob)
            with self.assertRaises(archive.ArchiveError) as caught:
                game = archive.read_json(path)
                archive.validate_journal(game, 'p2')
            self.assertIsInstance(caught.exception.code, str)
        path.write_bytes(b'{} ')
        with mock.patch.object(archive, 'MAX_DOCUMENT_BYTES', 2):
            with self.assertRaisesRegex(archive.ArchiveError, 'size limit'):archive.read_json(path)
        path.write_text(json.dumps(self.row)+'\n')
        with mock.patch.object(archive, 'MAX_LINE_BYTES', 2):
            with self.assertRaisesRegex(archive.ArchiveError, 'size limit'):list(archive.load_manifest(path))

    def test_chosen_reason_must_be_public_choice(self):
        for reason in ['no_public_action', 'fainted_before_moving', 'dragged', 'slp', 'invented']:
            self.game['opponent_moves'][0].update(tag='chosen', reason=reason); self._save_game()
            for consume in [archive.load_replay_bundle, lambda r: list(archive.iter_decisions(r))]:
                with self.subTest(reason=reason, consume=consume):
                    with self.assertRaises(archive.ArchiveError) as caught:consume(self.row)
                    self.assertEqual(caught.exception.code, 'conflicting_label_provenance')
        for reason in ['move', 'cant_named', 'switch', 'replacement']:
            self.game['opponent_moves'][0]['reason'] = reason; self._save_game()
            self.assertEqual(archive.load_replay_bundle(self.row)['opponent_moves'][0]['label_provenance'],
                             'reconstructed_public_choice')
            self.assertEqual(len(list(archive.iter_decisions(self.row))), 2)

    def test_duplicate_json_keys_rejected_in_both_journal_apis(self):
        path = Path(self.row['journal_path'])
        original = path.read_text()
        for replacement in ['"eligible":false,"eligible":true,"round":0',
                            '"label_provenance":"replay_filler","label_provenance":"captured_submission","round":0',
                            '"nested":{"key":1,"key":2},"round":0']:
            path.write_text(original.replace('"round": 0', replacement))
            self.row['journal_file_sha256'] = archive.file_sha256(path)
            for consume in [archive.load_replay_bundle, lambda r: list(archive.iter_decisions(r))]:
                with self.subTest(replacement=replacement, consume=consume):
                    with self.assertRaises(archive.ArchiveError) as caught:consume(self.row)
                    self.assertEqual(caught.exception.code, 'duplicate_json_key')

    def test_duplicate_json_keys_rejected_in_manifest_and_telemetry(self):
        path = Path(self.tmp.name)/'manifest.jsonl'
        for value in [json.dumps(self.row)[:-1]+',"split":"validation"}',
                      json.dumps(self.row)[:-1]+',"nested":{"key":1,"key":2}}']:
            path.write_text(value+'\n')
            with self.assertRaises(archive.ArchiveError) as caught:list(archive.load_manifest(path))
            self.assertEqual(caught.exception.code, 'duplicate_json_key')
        path = Path(self.row['telemetry_path'])
        first, second = path.read_text().splitlines()
        for suffix in [',"played_action_index":4}', ',"nested":{"key":1,"key":2}}']:
            path.write_text(first[:-1]+suffix+'\n'+second+'\n')
            self.row['telemetry_sha256'] = archive.file_sha256(path)
            for consume in [archive.load_own_actions, archive.load_replay_bundle]:
                with self.assertRaises(archive.ArchiveError) as caught:consume(self.row)
                self.assertEqual(caught.exception.code, 'duplicate_json_key')

    def test_invalid_row_and_reference_shapes_have_registered_codes(self):
        cases = [(None, 'expected_object'), ([], 'expected_object'), (0, 'expected_object')]
        for change, code in [({'replay_refs': None}, 'malformed_replay_reference'),
                             ({'replay_refs': {}}, 'malformed_replay_reference'),
                             ({'replay_refs': [None]}, 'malformed_replay_reference'),
                             ({'replay_refs': [{'path': 3, 'sha256': 'x', 'role': 'fixture'}]}, 'malformed_replay_reference'),
                             ({'replay_refs': [{'path': 'bad\x00path', 'sha256': 'x', 'role': 'fixture'}]}, 'invalid_input_path'),
                             ({'telemetry_path': 3}, 'invalid_input_path'),
                             ({'telemetry_path': []}, 'invalid_input_path'),
                             ({'telemetry_path': 'bad\x00path'}, 'invalid_input_path'),
                             ({'journal_path': 'bad\x00path'}, 'invalid_input_path')]:
            cases.append((dict(self.row, **change), code))
        for row, code in cases:
            for consume in [archive.load_replay_bundle, lambda r: list(archive.iter_decisions(r)), archive.load_own_actions]:
                with self.subTest(row=row, consume=consume):
                    with self.assertRaises(archive.ArchiveError) as caught:consume(row)
                    self.assertEqual(caught.exception.code, code)
        for path in [None, 3, [], 'bad\x00path']:
            for consume in [archive.read_json, archive.file_sha256, lambda p: list(archive.load_manifest(p))]:
                with self.assertRaises(archive.ArchiveError) as caught:consume(path)
                self.assertEqual(caught.exception.code, 'invalid_input_path')

    def test_manifest_total_bytes_and_rows_are_bounded(self):
        path = Path(self.tmp.name)/'manifest.jsonl'
        other = dict(self.row, game_id='fixture:1', journal_file_sha256='f'*64)
        first = json.dumps(self.row)+'\n'
        path.write_text(first+json.dumps(other)+'\n')
        with mock.patch.object(archive, 'MAX_MANIFEST_BYTES', len(first.encode())+1):
            with self.assertRaises(archive.ArchiveError) as caught:list(archive.load_manifest(path))
            self.assertEqual(caught.exception.code, 'manifest_size_limit_exceeded')
        with mock.patch.object(archive, 'MAX_MANIFEST_ROWS', 1):
            with self.assertRaises(archive.ArchiveError) as caught:list(archive.load_manifest(path))
            self.assertEqual(caught.exception.code, 'manifest_row_limit_exceeded')

    def test_journal_and_telemetry_action_counts_are_bounded(self):
        with mock.patch.object(archive, 'MAX_ACTIONS', 1):
            with self.assertRaises(archive.ArchiveError) as caught:archive.validate_journal(self.game, 'p2')
            self.assertEqual(caught.exception.code, 'action_count_limit_exceeded')
            row = dict(self.row, decision_count=1, own_decision_count=1)
            with self.assertRaises(archive.ArchiveError) as caught:archive.load_own_actions(row)
            self.assertEqual(caught.exception.code, 'action_count_limit_exceeded')

    def test_telemetry_line_bound_precedes_whitespace_filter(self):
        path = Path(self.row['telemetry_path'])
        for data in [' '*11+'\n', json.dumps({'owner': 'p2', 'extra': 'ignored'})+'\n']:
            path.write_text(data); self.row['telemetry_sha256'] = archive.file_sha256(path)
            with mock.patch.object(archive, 'MAX_LINE_BYTES', 10):
                with self.assertRaises(archive.ArchiveError) as caught:archive.load_own_actions(self.row)
                self.assertEqual(caught.exception.code, 'telemetry_line_limit_exceeded')

    def test_telemetry_indices_require_exact_integers(self):
        path = Path(self.row['telemetry_path'])
        first = {'owner': 'p1', 'decision_index': 0, 'played_action_index': 5}
        last = {'owner': 'p1', 'decision_index': 1, 'played_action_index': 1}
        for value in [False, 0.0, '0', None]:
            path.write_text(json.dumps(dict(first, decision_index=value))+'\n'+json.dumps(last)+'\n')
            self.row['telemetry_sha256'] = archive.file_sha256(path)
            with self.assertRaises(archive.ArchiveError) as caught:archive.load_own_actions(self.row)
            self.assertEqual(caught.exception.code, 'invalid_own_action')
        for field, value in [('attempted_action_index', 5.0), ('attempted_action_index', True),
                             ('attempted_action_index', None), ('decision_index', False)]:
            retry = {'schema': 'v2f.trapped-switch.v1', 'decision_index': 0,
                     'played_action_index': 2, 'attempted_action_index': 5}
            retry[field] = value
            path.write_text('\n'.join(json.dumps(x) for x in [first, retry, last])+'\n')
            self.row['telemetry_sha256'] = archive.file_sha256(path)
            with self.assertRaises(archive.ArchiveError) as caught:archive.load_own_actions(self.row)
            self.assertEqual(caught.exception.code, 'invalid_trapped_correction_join')

    def test_surrogate_paths_fail_with_registered_code(self):
        path = 'bad'+chr(0xD800)+'path'
        for consume in [archive.read_json, archive.file_sha256, lambda p: list(archive.load_manifest(p))]:
            with self.assertRaises(archive.ArchiveError) as caught:consume(path)
            self.assertEqual(caught.exception.code, 'invalid_input_path')
        for change in [{'journal_path': path}, {'telemetry_path': path},
                       {'replay_refs': [{'path': path, 'sha256': 'x', 'role': 'fixture'}]}]:
            row = json.loads(json.dumps(dict(self.row, **change)))
            for consume in [archive.load_replay_bundle, lambda r: list(archive.iter_decisions(r)), archive.load_own_actions]:
                with self.assertRaises(archive.ArchiveError) as caught:consume(row)
                self.assertEqual(caught.exception.code, 'invalid_input_path')

    def test_excluded_telemetry_requires_a_valid_own_seat(self):
        for value in [None, '', 0, [], 'p3', 'missing']:
            row = dict(self.row, split='excluded', own_seat=value)
            if value == 'missing':row.pop('own_seat')
            with self.assertRaises(archive.ArchiveError) as caught:archive.load_own_actions(row)
            self.assertEqual(caught.exception.code, 'invalid_own_seat')

    def test_malformed_public_inputs_never_raise_native_exceptions(self):
        values = [None, 0, True, '', [], {}, ['x'], {'bad': None}]
        calls = []
        for value in values:
            calls.extend([(archive.read_json, value), (archive.file_sha256, value),
                          (lambda p: list(archive.load_manifest(p)), value)])
            for field in self.row:
                row = dict(self.row, **{field: value})
                calls.extend((consume, row) for consume in
                             [archive.load_replay_bundle, lambda r: list(archive.iter_decisions(r)), archive.load_own_actions])
        for consume, value in calls:
            with self.subTest(consume=consume, value=value):
                try:consume(value)
                except archive.ArchiveError as error:self.assertIn(error.code, archive.ERROR_CODES)
                except Exception as error:self.fail(f'native exception {type(error).__name__}: {error}')
        config = {'battle_base': 100, 'fp_base': 200, 'cluster_stop': 50,
                  'finished_unix': 9, 'cutoff_unix': 10, 'validation_modulus': 10,
                  'validation_residue': 0}
        for field in config:
            for value in values+[float('nan'), float('inf')]:
                try:archive.split_for_game(102, 202, **dict(config, **{field: value}))
                except archive.ArchiveError as error:self.assertEqual(error.code, 'invalid_validation_rule')
                except Exception as error:self.fail(f'native split exception {type(error).__name__}: {error}')
        for value in [b'unsupported', {1: 'number', 'mixed': 'key'}, {1, 2}]:
            with self.assertRaises(archive.ArchiveError) as caught:archive.canonical_sha256(value)
            self.assertEqual(caught.exception.code, 'invalid_json')

    def test_team_preview_is_unsupported(self):
        self.game['opponent_moves'][0]['choice'] = 'team 123456'
        with self.assertRaisesRegex(archive.ArchiveError, 'unsupported'):
            archive.validate_journal(self.game, 'p2')

    def test_changed_replay_reference_refused(self):
        self.row['replay_refs'] = [{'path': self.row['telemetry_path'], 'sha256': '0'*64, 'role': 'fixture'}]
        with self.assertRaisesRegex(archive.ArchiveError, 'input changed'):
            archive.load_replay_bundle(self.row)

    def test_journal_integrity(self):
        for field, value in [('round', 0), ('seat', 'p1'), ('action', 9), ('choice', '')]:
            with self.subTest(field=field):
                game = json.loads(json.dumps(self.game))
                game['opponent_moves'][1][field] = value
                with self.assertRaises(archive.ArchiveError):
                    archive.validate_journal(game, 'p2')

    def test_recording_failures_refused(self):
        self.game['opponent_moves_record_failures'] = 1
        with self.assertRaisesRegex(archive.ArchiveError, 'recording failures'):
            archive.validate_journal(self.game, 'p2')

    def test_frozen_domain_and_cutoff(self):
        def split(battle=102, fp=202, finished=9):
            return archive.split_for_game(battle, fp, battle_base=100, fp_base=200,
                                          cluster_stop=50, finished_unix=finished, cutoff_unix=10)
        self.assertEqual(split()[0], 'train')
        self.assertEqual(split(100, 200)[0], 'validation')
        for args in [(150, 250, 9), (102, 203, 9), (102, 202, 10), (102, 202, None)]:
            self.assertEqual(split(*args)[0], 'excluded')

    def test_no_cross_split_seed_even_when_filtering(self):
        path = Path(self.tmp.name) / 'manifest.jsonl'
        for changed_field in ['battle_seed', 'fp_seed']:
            other = dict(self.row, game_id='fixture:1', split='validation')
            other[changed_field] += 1
            path.write_text(json.dumps(self.row)+'\n'+json.dumps(other)+'\n')
            with self.assertRaisesRegex(archive.ArchiveError, 'crosses splits'):
                list(archive.load_manifest(path, split='train'))

    def test_source_files_are_unchanged(self):
        before = {key: archive.file_sha256(self.row[key]) for key in ['journal_path', 'telemetry_path']}
        list(archive.iter_decisions(self.row)); archive.load_replay_bundle(self.row)
        self.assertEqual(before, {key: archive.file_sha256(self.row[key]) for key in before})


if __name__ == '__main__':
    unittest.main()
