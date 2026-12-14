"""CPU tests. All bank rows and outcomes are inert fixtures."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import shutil
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pokezero import v5_progress_evaluation as progress, v5_progress_report as report, v5_run as run


class ProgressEvaluationTests(unittest.TestCase):
    def test_banks_respect_protected_inventory_and_explicit_s0_pair_permission(self):
        banks = {name: [
            dict(seed=10+i*10+k, offset=k, teams={'p1': f'{name}-{k}-A', 'p2': f'{name}-{k}-B'})
            for k in range(2)] for i, name in enumerate(progress.OPPONENTS)}
        inventory = dict(complete=True, seed_ranges=[], packed_team_sha256s=[])
        progress.validate_banks(banks, inventory, pairs_per_opponent=2)
        inventory['seed_ranges'] = [dict(start=10, stop=11, owner='training')]
        with self.assertRaisesRegex(ValueError, 'overlap'):
            progress.validate_banks(banks, inventory, pairs_per_opponent=2)
        inventory['seed_ranges'][0]['owner'] = 's0_registered_overlap'
        inventory['registered_s0_pairs'] = {'foul_play:10': run._sha(banks['foul_play'][0]['teams'])}
        with self.assertRaisesRegex(ValueError, 'overlap'):
            progress.validate_banks(banks, inventory, pairs_per_opponent=2)
        inventory['seed_ranges'] = [dict(start=20, stop=21, owner='s0_registered_overlap')]
        original = banks['champion_9375'][0]['teams']
        inventory['registered_s0_pairs'] = {'champion_9375:20': run._sha(original)}
        progress.validate_banks(banks, inventory, pairs_per_opponent=2)
        banks['champion_9375'][0]['teams'] = {'p1': original['p2'], 'p2': original['p1']}
        with self.assertRaisesRegex(ValueError, 'overlap'):
            progress.validate_banks(banks, inventory, pairs_per_opponent=2)

    def test_only_100m_plan_enables_uncertain_switches_by_default(self):
        runtime = dict(sha256='runtime')
        actor = dict(policy='raw_greedy', inference='float32', runtime='runtime', label_vocabulary='labels')
        opponents = dict(foul_play={}, champion_9375=dict(policy='untouched_raw_greedy', runtime='runtime'),
                         max_damage=dict(policy='max_damage_seeded_ties', runtime='runtime'))
        profile = dict(schema=progress.SCHEMA, runtime=runtime, label_vocabulary_sha256='labels',
            actor_law_sha256=run._sha(actor), simulator_sha256='showdown', max_requests=250, inventory={},
            banks={name: {} for name in opponents}, shards={name: 1 for name in opponents},
            foul_play={'config': {}}, opponent_sha256s={name: 'checkpoint' for name in opponents},
            opponent_law_sha256s={name: run._sha(law) for name, law in opponents.items()})
        protocol = SimpleNamespace(sha256='protocol', document=lambda: profile)
        # an undeclared (non-archive) actor file: load_profile binds and reads it for declarations, finding none
        actor = tempfile.NamedTemporaryFile(suffix='.npz')
        self.addCleanup(actor.close)
        actor.write(b'test actor')
        actor.flush()
        request = SimpleNamespace(protocol_sha256='protocol', declared_games=1_000_000, run_directory=Path('.'),
                                  declaration_sha256='a' * 64, archive_path=Path(actor.name),
                                  snapshot=SimpleNamespace(archive_sha256=run._file_sha(actor.name)))

        def artifact(value):
            data = {'showdown': {'compiled_tree_sha256': 'showdown'}} if value is runtime else [{}]
            return SimpleNamespace(document=lambda: data)

        for games, enabled in (
            (range(2_000_000), False),
            (asdict(run.GameRange('campaign', 0, 5_000_000, 1, 1, 1)), False),
            (asdict(run.GameRange('campaign', 0, 100_000_000, 1, 1, 1)), True),
        ):
            with self.subTest(games=games), patch.object(progress, '_ref', side_effect=artifact), \
                    patch.object(progress, 'validate_banks'), \
                    patch.object(progress.deferred, 'read_milestone', return_value=request), \
                    patch.object(progress.deferred, 'read_evaluation_declaration', return_value={
                        'evaluation': {'interval_games': 1_000_000},
                        'iterations': [[{'games': games}]],
                    }):
                _, effective, _ = progress.load_profile(None, protocol)
            self.assertIs(effective[progress.TRAP_SWITCH_SETTING], enabled)
            self.assertEqual(effective['actor_law_sha256'] != profile['actor_law_sha256'], enabled)
            self.assertEqual(effective['opponent_law_sha256s']['champion_9375'] !=
                             profile['opponent_law_sha256s']['champion_9375'], enabled)

    def identity(self, *, seat='p1', checkpoint='c'):
        request = SimpleNamespace(snapshot=SimpleNamespace(checkpoint_sha256=checkpoint, archive_sha256='a'))
        profile = dict(simulator_sha256='s', actor_law_sha256='l', max_requests=250,
                       opponent_sha256s={'foul_play': 'fingerprint'}, opponent_law_sha256s={'foul_play': 'law'},
                       foul_play={'config': {'foulplay_random_seed': 31}})
        return progress.cell_identity(request, profile, 'foul_play',
            dict(seed=10, offset=0, teams=dict(p1='team-a', p2='team-b')), seat)

    def test_shared_registry_reuses_only_exact_cells(self):
        with tempfile.TemporaryDirectory() as directory:
            cell = self.identity()
            play = Mock(return_value=('p1', 'terminal-witness'))
            first = progress.run_shared_cell(directory, cell, play)
            self.assertEqual(first['win'], 1)
            self.assertEqual(progress.run_shared_cell(directory, dict(cell), play), first)
            play.assert_called_once()
            other = self.identity(seat='p2')
            unknown = progress.run_shared_cell(directory, other, Mock(side_effect=RuntimeError('lost engine')))
            self.assertEqual(unknown['status'], 'UNKNOWN')
            self.assertEqual(progress.run_shared_cell(directory, other, play), unknown)
            play.assert_called_once()
            progress.run_shared_cell(directory, self.identity(checkpoint='different'), play)
            self.assertEqual(play.call_count, 2)

    def test_progress_only_unknown_retries_once_without_overwriting_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = self.identity()
            play = Mock(side_effect=[RuntimeError('lost engine'), ('p1', {'witness': 'finished'})])
            value = progress.run_shared_cell(directory, identity, play, retry_unknown=True)
            self.assertEqual((value['status'], value['prior_unknown_attempts']), ('COMPLETE', 1))
            digest = run._sha(identity)
            slot = Path(directory) / digest[:2] / digest
            original = json.loads((slot / 'attempt-0.json').read_bytes())
            self.assertEqual(original['status'], 'UNKNOWN')
            self.assertEqual(value['started_unix'], original['started_unix'])
            self.assertEqual(progress.run_shared_cell(directory, identity, play, retry_unknown=True), value)
            self.assertEqual(play.call_count, 2)
            self.assertEqual(progress.summarize_panel([[value]])['prior_unknown_attempts'], 1)

    def test_progress_only_interruption_resumes_the_unstarted_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = self.identity()
            with self.assertRaises(KeyboardInterrupt):
                progress.run_shared_cell(directory, identity, Mock(side_effect=KeyboardInterrupt), retry_unknown=True)
            play = Mock(side_effect=RuntimeError('broken simulator'))
            value = progress.run_shared_cell(directory, identity, play, retry_unknown=True)
            self.assertEqual((value['status'], value['prior_unknown_attempts']), ('UNKNOWN', 1))
            progress.run_shared_cell(directory, identity, play, retry_unknown=True)
            play.assert_called_once_with()

    def test_interrupted_cell_remains_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(KeyboardInterrupt):
                progress.run_shared_cell(directory, self.identity(), Mock(side_effect=KeyboardInterrupt))
            play = Mock()
            row = progress.run_shared_cell(directory, self.identity(), play)
            self.assertEqual((row['status'], row['win']), ('UNKNOWN', None))
            play.assert_not_called()

    def test_interval_groups_pairs_and_preserves_missing_denominator(self):
        win = dict(status='COMPLETE', win=1)
        loss = dict(status='COMPLETE', win=0)
        unknown = dict(status='UNKNOWN', win=None)
        independent = [[win, win]]*125 + [[win, loss]]*250 + [[loss, loss]]*125
        correlated = [[win, win]]*250 + [[loss, loss]]*250
        first = progress.summarize_panel(independent)
        second = progress.summarize_panel(correlated)
        self.assertAlmostEqual(first['ci95'][1]-.5, .031, delta=.001)
        self.assertAlmostEqual(second['ci95'][1]-.5, .044, delta=.001)
        missing = progress.summarize_panel([[win, unknown], [loss, None]])
        self.assertEqual((missing['games_completed'], missing['unknown'], missing['pending']), (2, 1, 1))
        self.assertEqual(missing['identification_bounds'], [.25, .75])

    def test_shards_cover_both_seats_of_every_pair_once(self):
        offsets = [i for shard in range(16) for lane in progress.shard_offsets(500, 16, shard, 4) for i in lane]
        self.assertEqual(sorted(offsets), list(range(500)))

    def test_foul_play_keeps_packed_physical_teams_when_model_seats_swap(self):
        from pokezero.foulplay_bridge import _controlled_players
        teams = dict(p1='packed-one', p2='packed-two')
        for seat, other in (('p1', 'p2'), ('p2', 'p1')):
            cfg = SimpleNamespace(pokezero_player=seat, foulplay_player=other,
                                  pokezero_username='Current', foulplay_username='FP')
            users = _controlled_players(cfg, progress._packed(teams))
            self.assertEqual(users[seat]['name'], 'Current')
            self.assertEqual({key: row['team'] for key, row in users.items()}, teams)
            self.assertEqual(_controlled_players(cfg, None), {seat: 'Current', other: 'FP'})

    def test_native_randbats_honors_both_packed_teams_in_pinned_showdown(self):
        from pokezero.local_showdown import default_showdown_root
        node = shutil.which('node')
        source = default_showdown_root()
        sim = source/'dist'/'sim'
        if not node or not (sim/'index.js').is_file():
            self.skipTest('pinned compiled Showdown is not installed')
        revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
        if revision != 'f76228a1354b5d0f307ca2d16101294ad3a2308b':
            self.skipTest('requires bound Showdown revision')
        script = """
const {Battle, Teams} = require(process.argv[1]);
const battle = new Battle({formatid:'gen3randombattle', seed:[1,2,3,4]});
battle.setPlayer('p1',{name:'A',team:Teams.pack([{species:'Magikarp',moves:['splash'],level:73}])});
battle.setPlayer('p2',{name:'B',team:Teams.pack([{species:'Caterpie',moves:['tackle'],level:41}])});
console.log(JSON.stringify(battle.sides.map(side=>side.pokemon.map(p=>[p.species.id,p.level]))));
battle.destroy();
"""
        data = json.loads(subprocess.check_output([node, '-e', script, str(sim)], timeout=15))
        self.assertEqual(data, [[['magikarp', 73]], [['caterpie', 41]]])

    def test_final_roster_and_active_start_appear_in_progress(self):
        from pokezero.v5_evaluation import Artifact
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request_path = root/'request'
            request_path.write_text(json.dumps({'published_unix': 100}))
            dispatch = Artifact(str(request_path), run._file_sha(request_path))
            request = SimpleNamespace(declared_games=1_000_000, declaration_sha256='decl', run_directory=root)
            banks = {n: [{}]*1000 for n in progress.OPPONENTS}
            profile = {'shared_cell_registry': str(root)}
            def identity(_request, _profile, opponent, _row, seat):
                return {'opponent': opponent, 'seat': seat}
            with patch.object(progress, 'load_profile', return_value=(request, profile, banks)), \
                    patch.object(progress, 'cell_identity', side_effect=identity), \
                    patch.object(progress, 'read_shared_cell', return_value=None), \
                    patch.object(progress, 'read_shared_start', return_value={'started_unix': 117}):
                row = progress.summarize(dispatch, dispatch, root)
            self.assertTrue(row['work_started'])
            self.assertEqual(row['published_unix'], 100)
            self.assertAlmostEqual(row['queue_wait_seconds'], 17)
            self.assertFalse(row['complete'])
            self.assertEqual([row['panel'][n]['games_declared'] for n in progress.OPPONENTS], [1000, 2000, 2000])

    def test_staged_request_keeps_original_bytes_and_checks_copied_artifacts(self):
        from pokezero import v5_deferred_evaluation as deferred, v5_evaluation as evaluation
        with tempfile.TemporaryDirectory() as directory:
            staging = Path(directory).resolve()
            original = staging/'source-root-not-mounted'
            root = staging/'staged-root'
            (root/'artifacts').mkdir(parents=True)
            checkpoint, archive = root/'artifacts'/'train.pt', root/'artifacts'/'actor.npz'
            checkpoint.write_bytes(b'test checkpoint')
            archive.write_bytes(b'test actor')
            protocol_sha = 'b'*64
            games = asdict(run.GameRange('campaign', 0, 1, 1, 1, 1))
            declaration = dict(model={'fixture': True}, iterations=[[{'games': games}]],
                evaluation=run.EvaluationProtocol(protocol_sha, 1, 'deferred').metadata())
            (root/'declaration.json').write_text(run._json(declaration))
            snapshot = run.Snapshot(0, 'artifacts/train.pt', run._file_sha(checkpoint),
                'artifacts/actor.npz', run._file_sha(archive), run._sha(declaration['model']))
            original_request = run.EvaluationRequest(1, run._sha(declaration), protocol_sha, snapshot,
                original, original/snapshot.checkpoint, original/snapshot.archive)
            dispatch = deferred.publish_dispatch(original_request, None, original_request.declaration_sha256)
            copied = root/dispatch.request
            copied.parent.mkdir(parents=True)
            copied.write_bytes((original/dispatch.request).read_bytes())
            reference = evaluation.Artifact(str(copied), dispatch.request_sha256)
            self.assertEqual(deferred.read_milestone(reference, staged_run_root=root).archive_path, archive)
            value = json.loads(copied.read_bytes())
            self.assertEqual(value['request']['run_directory'], str(original))
            with patch.object(deferred.time, 'time', return_value=value['published_unix']+17):
                self.assertEqual(deferred.publish_dispatch(original_request, None, original_request.declaration_sha256),
                                 dispatch)
            archive.write_bytes(b'wrong actor')
            with self.assertRaisesRegex(ValueError, 'frozen evaluation input differs'):
                deferred.read_milestone(reference, staged_run_root=root)

    def test_staged_void_and_in_flight_shared_cell_are_refused(self):
        from pokezero import v5_deferred_evaluation as deferred, v5_evaluation as evaluation
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            original, staged = base/'original', base/'staged'
            for root in (original, staged):
                (root/'artifacts').mkdir(parents=True)
                (root/'artifacts/train.pt').write_bytes(b'test checkpoint')
                (root/'artifacts/actor.npz').write_bytes(b'test actor')
            policy = run.EvaluationProtocol('b'*64, 1, 'deferred')
            declaration = dict(model={'fixture': True}, iterations=[[{'games':[{}]}]], evaluation=policy.metadata())
            (staged/'declaration.json').write_text(run._json(declaration))
            snapshot = run.Snapshot(0, 'artifacts/train.pt', run._file_sha(original/'artifacts/train.pt'),
                'artifacts/actor.npz', run._file_sha(original/'artifacts/actor.npz'), run._sha(declaration['model']))
            identity = run.EvaluationRequest(1, run._sha(declaration), policy.protocol_sha256, snapshot,
                original, original/snapshot.checkpoint, original/snapshot.archive)
            dispatched = deferred.publish_dispatch(identity, None, identity.declaration_sha256)
            copied = staged/dispatched.request
            copied.parent.mkdir(parents=True)
            copied.write_bytes((original/dispatched.request).read_bytes())
            reference = evaluation.Artifact(str(copied), dispatched.request_sha256)
            request = deferred.read_milestone(reference, staged_run_root=staged)
            owner = deferred.MilestoneDispatch(original, policy, {0: 1}, identity.declaration_sha256)

            def evaluate():
                owner.publish_committed(snapshot, report_error=lambda _: None,
                    full_checkpoint=dict(path='artifacts/different.pt', sha256='f'*64))
                return 'p1', {}

            with self.assertRaises(deferred.VoidEvaluation):
                progress.run_shared_cell(base/'registry', {'seat': 'p1'}, evaluate,
                    require_live=lambda: deferred.require_live_milestone(request, published_root=original))
            self.assertFalse(list((base/'registry').glob('*/*/result.json')))
            self.assertFalse(list((base/'registry').glob('*/*/attempt-*.json')))
            with self.assertRaises(deferred.VoidEvaluation):
                deferred.read_milestone(reference, staged_run_root=staged)
            # The evaluator cluster can see a copied receipt even when the source root is unavailable.
            receipt = (original/dispatched.request).with_name('evaluation-void.json')
            copied.with_name(receipt.name).write_bytes(receipt.read_bytes())
            original.rename(base/'unmounted')
            with self.assertRaises(deferred.VoidEvaluation):
                deferred.read_milestone(reference, staged_run_root=staged)

    def test_native_guarded_switches_resolve_both_seats_at_one_boundary(self):
        from _showdown_root import has_showdown, showdown_root
        from pokezero.env import BattleStartOverride
        from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv
        from pokezero.v5_python_collection import OwningEnv

        if not has_showdown():
            self.skipTest('requires pinned Showdown')
        root = showdown_root()
        pack = """
const {Teams} = require(process.argv[1] + '/dist/sim/teams.js');
const m = species => ({species, moves: ['splash'], level: 80, gender: 'F'});
console.log(JSON.stringify({p1: Teams.pack([m('Ditto'), m('Murkrow')]),
  p2: Teams.pack([m('Nosepass'), m('Abra')])}));
"""
        teams = json.loads(subprocess.check_output(['node', '-e', pack, str(root)], text=True))
        choices = {'p1': 'switch 2', 'p2': 'switch 2'}
        for trapped in ((), ('p1',), ('p2',), ('p1', 'p2')):
            with self.subTest(trapped=trapped):
                env = OwningEnv(LocalShowdownConfig(showdown_root=root, read_timeout_seconds=3))
                try:
                    LocalShowdownEnv.reset_with_start_override(env, seed=51087,
                        start_override=BattleStartOverride(player_teams=teams,
                            format_id='gen3customgame', observation_format_id='gen3customgame'))
                    before = env.snapshot()
                    native = deepcopy(before.bridge_snapshot)
                    for slot, seat in enumerate(choices):
                        native['battle']['sides'][slot]['pokemon'][0].update(
                            maybeTrapped=True, trapped='hidden' if seat in trapped else False)
                        native['boundaryRequests'][seat]['active'][0]['maybeTrapped'] = True
                    env.restore(replace(before, bridge_snapshot=native))
                    retry = Mock(return_value='move 1')
                    env.step_with_guarded_switches(choices, choices, retry, submission_id=0)
                    self.assertEqual(tuple(call.args[0] for call in retry.call_args_list), trapped)
                    for seat, lines in env.owner_lines.items():
                        self.assertIn('|turn|2', lines)
                        self.assertEqual(any(line.startswith('|error|[Unavailable choice]') for line in lines),
                                         seat in trapped)
                finally:
                    env.close()

    def test_mixed_showdown_keeps_9375_and_max_damage_on_their_own_seats(self):
        class Environment:
            def reset_with_start_override(self, *, seed, start_override):
                self.start = start_override.player_teams
                self.ended = None
                self.owner_lines = {s: ['|player|p1|Alpha', '|player|p2|Beta', f'|private-{s}']
                                    for s in ('p1', 'p2')}
            def terminal(self):
                return self.ended
            def requested_players(self):
                return ('p1', 'p2')
            def observe(self, seat):
                return seat
            def _choices_for_actions(self, actions):
                return {seat: 'move 1' for seat in actions}
            def step(self, actions):
                for stream in self.owner_lines.values():
                    stream.append('|win|Beta')
                self.ended = SimpleNamespace(winner='p2', capped=False)
        def owner():
            actor = Mock(generation=0, prefix_sha256='sha')
            actor.decide.return_value = SimpleNamespace(action_index=0)
            actor.choice.return_value = 'move 1'
            actor.tentative_switch.return_value = False
            actor.close_game.return_value = {'status': 'CLOSED'}
            return actor
        row = dict(seed=123, teams=dict(p1='literal-a', p2='literal-b'))
        for seat, other in (('p1', 'p2'), ('p2', 'p1')):
            current, original = owner(), owner()
            current_factory, original_factory = Mock(), Mock()
            current_factory.create_actor.return_value = current
            original_factory.actor.return_value = original
            env = Environment()
            runtime = object()
            result = progress._mixed_game(env, current_factory, (original_factory, runtime),
                                          row, seat, 2, 'bound-cell')
            self.assertEqual(result, ('p2', '|win|Beta'))
            original_factory.actor.assert_called_once_with(runtime)
            self.assertIn(f'|private-{seat}', current.accept_owner_stream.call_args_list[0].kwargs['lines'])
            self.assertIn(f'|private-{other}', original.accept_owner_stream.call_args_list[0].kwargs['lines'])
            self.assertEqual(env.start, row['teams'])
            bot = Mock()
            bot.select_action.return_value = SimpleNamespace(action_index=0)
            progress._mixed_game(env, current_factory, bot, row, seat, 2, 'bot-cell')
            self.assertEqual(bot.select_action.call_args.args, (other,))

    def test_report_keeps_one_row_per_milestone_and_pending_lag(self):
        with tempfile.TemporaryDirectory() as directory:
            panel = {n: dict(games_declared=1_000, games_completed=900, unknown=100, pending=0,
                             ci95=[.2, .45], win_rate=.3) for n in progress.OPPONENTS}
            summary = dict(schema=progress.SCHEMA, declared_games=1_000_000, dispatch_sha256='a',
                protocol_sha256='b', declaration_sha256='c', complete=True, observed_unix=150,
                published_unix=100, work_started=True, queue_wait_seconds=15, eval_lag_seconds=50, panel=panel)
            root = Path(directory)
            report.update_report(root, [summary], training_games=3_000_000, now=200)
            table = (root/'showdown-progress.md').read_text()
            self.assertEqual(table.count('| 1,000,000 |'), 1)
            self.assertIn('| 3,000,000 | Queued', table)
            self.assertIn('2 milestones behind', table)
            self.assertIn('900 complete, 100 unknown', table)
            self.assertIn('<polyline', (root/'showdown-progress.svg').read_text())
            with self.assertRaisesRegex(ValueError, 'changed'):
                report.update_report(root, [dict(summary, dispatch_sha256='x')], training_games=3_000_000)
            self.assertEqual(json.loads((root/'showdown-progress.json').read_bytes())['rows'], [summary])


# Declared operation on the staged progress caller (P1-1): refused by name from any ONE side alone (the run's declaration,
# its runtime document, the actor archive's own metadata), before an actor is built or a stored cell result is read.
DEC = 'sets-24c80eef'
REV = '0123456789abcdef0123456789abcdef01234567'   # a stand-in revision: presence alone refuses, so none is registered


def _actor_archive(metadata):
    """A minimal actor archive: only its metadata_json, as v5_model.export writes it."""
    import io
    import numpy as np
    buffer = io.BytesIO()
    np.savez_compressed(buffer, metadata_json=np.frombuffer(json.dumps(metadata, sort_keys=True).encode(), np.uint8))
    return buffer.getvalue()


def _run_sides():
    from pokezero import set_source
    return {'set_source': DEC,
            'set_source_sha256': set_source.LINEAGES[DEC].sha256,   # alone: an orphan lineage digest
            'mechanics_revision': REV,
            'v5_calc_sha256': 'a' * 64}                             # alone: the commitment without a source


RUNTIME_SIDES = {'set_source': dict(name=DEC, root='/unit/sets'), 'mechanics_revision': REV}


def _archive_sides():
    return dict(_run_sides(), v5_calc=dict(version='v1'))


class _Stop(Exception):
    pass


class StagedDeclaredRefusalTests(unittest.TestCase):
    """The staged progress caller evaluates undeclared runs only (no declared caller exists)."""

    def test_the_archive_side_reads_only_the_bytes_its_request_binds(self):
        # The archive's declarations are parsed from bytes read once and checked against the request's archive digest;
        # bytes that are not the bound archive are refused before anything is parsed from them.
        import hashlib
        from pokezero import v5_deferred_evaluation as deferred
        with tempfile.TemporaryDirectory() as root:
            archive = Path(root) / 'actor.npz'
            archive.write_bytes(b'not the bound archive')
            bound = hashlib.sha256(b'the bound archive').hexdigest()
            request = SimpleNamespace(archive_path=str(archive), snapshot=SimpleNamespace(archive_sha256=bound))
            with self.assertRaises(ValueError) as caught:
                deferred.refuse_staged_declared_archive(request)
            self.assertIn(f'not the bound {bound}', str(caught.exception))
            request.snapshot.archive_sha256 = hashlib.sha256(b'not the bound archive').hexdigest()
            deferred.refuse_staged_declared_archive(request)   # the bound bytes, a non-archive: it declares nothing

    def milestone(self, base, *, staged=True, declaration=None, runtime=None, archive=None, champion=False):
        """A deferred milestone as the trainer publishes it (MilestoneDispatch, protocol None), copied to a staged root
        (or read in place), with a progress profile naming its registry. Returns (dispatch, protocol, registry)."""
        from pokezero import v5_evaluation as evaluation
        original, copy = base/'original', base/'staged'
        root = copy if staged else original
        actor = b'test actor' if archive is None else _actor_archive(dict(archive, schema='pokezero.gpu_actor.v5'))
        for directory in (original, copy):
            (directory/'artifacts').mkdir(parents=True)
            (directory/'artifacts/train.pt').write_bytes(b'test checkpoint')
            (directory/'artifacts/actor.npz').write_bytes(actor)
        registry = base/'registry'
        refs = dict(runtime=dict(kind='runtime', sha256='runtime'), inventory=dict(kind='inventory'))
        opponents = dict(foul_play=dict(foulplay_random_seed=None),
                         champion_9375=dict(policy='untouched_raw_greedy', runtime='runtime'),
                         max_damage=dict(policy='max_damage_seeded_ties', runtime='runtime'))
        actor_law = dict(policy='raw_greedy', inference='float32', runtime='runtime', label_vocabulary='labels')
        profile = dict(schema=progress.SCHEMA, runtime=refs['runtime'], label_vocabulary_sha256='labels',
            actor_law_sha256=run._sha(actor_law), simulator_sha256='showdown', max_requests=250,
            inventory=refs['inventory'], banks={name: dict(kind='bank') for name in opponents},
            shards={name: 1 for name in opponents}, foul_play={'config': opponents['foul_play']},
            opponent_sha256s={name: 'checkpoint' for name in opponents},
            opponent_law_sha256s={name: run._sha(law) for name, law in opponents.items()},
            shared_cell_registry=str(registry))
        if champion:   # the lane's own identity check before it builds the actor
            from pokezero.live_protocol_actor import ActorContract
            profile['opponent_sha256s']['champion_9375'] = ActorContract.champion().checkpoint_sha256
        if staged:
            profile['staged_run_root'] = str(copy)
        path = base/'profile.json'
        path.write_text(run._json(profile))
        protocol = evaluation.Artifact(str(path), run._file_sha(path))
        games = asdict(run.GameRange('campaign', 0, 1_000_000, 1, 1, 1))
        document = dict(model={'fixture': True}, iterations=[[{'games': games}]],
                        evaluation=run.EvaluationProtocol(protocol.sha256, 1_000_000, 'deferred').metadata(),
                        **(declaration or {}))
        for directory in (original, copy):
            (directory/'declaration.json').write_text(run._json(document))
        snapshot = run.Snapshot(0, 'artifacts/train.pt', run._file_sha(original/'artifacts/train.pt'),
            'artifacts/actor.npz', run._file_sha(original/'artifacts/actor.npz'), run._sha(document['model']))
        request = run.EvaluationRequest(1_000_000, run._sha(document), protocol.sha256, snapshot,
                                        original, original/snapshot.checkpoint, original/snapshot.archive)
        published = deferred_module().publish_dispatch(request, None, request.declaration_sha256)
        if staged:
            (copy/published.request).parent.mkdir(parents=True)
            (copy/published.request).write_bytes((original/published.request).read_bytes())
        dispatch = evaluation.Artifact(str(root/published.request), published.request_sha256)
        runtime_document = dict(showdown=dict(compiled_tree_sha256='showdown'), **(runtime or {}))

        def ref(value):
            kind = value.get('kind')
            return SimpleNamespace(document=lambda: runtime_document if kind == 'runtime'
                                   else {} if kind == 'inventory'
                                   else [dict(seed=10, offset=0, teams=dict(p1='team-a', p2='team-b'))])
        self.patches(patch.object(progress, '_ref', side_effect=ref), patch.object(progress, 'validate_banks'))
        return dispatch, protocol, registry

    def patches(self, *patches):
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def callers(self, dispatch, protocol, registry):
        """The real staged progress callers: the CPU lane that builds the actor and plays cells, the summary and pending
        readers of stored cell results, and the deferred CLI the milestone dispatch launches."""
        output = Path(registry).parent/'summary.json'
        base = ['--dispatch', dispatch.path, '--dispatch-sha256', dispatch.sha256, '--protocol', protocol.path,
                '--protocol-sha256', protocol.sha256, '--registry', str(registry)]
        return {'lane': lambda: progress._evaluate_lane(dispatch, protocol, 'max_damage', registry, [0], [0, 1, 2, 3]),
                'summarize': lambda: progress.summarize(dispatch, protocol, registry),
                'pending': lambda: progress.pending_shards(dispatch, protocol, registry),
                'deferred CLI summarize': lambda: progress.main([*base, 'summarize', '--output', str(output)]),
                'deferred CLI pending': lambda: progress.main([*base, 'pending'])}

    def refused(self, pattern, **sides):
        """Every caller refuses with ``pattern`` before building an actor or reading any stored cell (a persisted result
        under the cell registry is never reused or accepted)."""
        for staged in (True, False):
            with tempfile.TemporaryDirectory() as directory:
                dispatch, protocol, registry = self.milestone(Path(directory).resolve(), staged=staged, **sides)
                # a stored result already sits in the registry: it must not be read
                stored = registry/'ab'/('ab' + 'c'*62)/'result.json'
                stored.parent.mkdir(parents=True)
                stored.write_text('{"stored": true}')
                for name, call in self.callers(dispatch, protocol, registry).items():
                    factory = Mock(side_effect=AssertionError('an actor was built'))
                    reuse = Mock(side_effect=AssertionError('a stored cell was reused'))
                    read = Mock(side_effect=AssertionError('a stored cell was read'))
                    start = Mock(side_effect=AssertionError('a stored start was read'))
                    with self.subTest(staged=staged, caller=name), \
                            patch.object(progress.os, 'sched_setaffinity', create=True), \
                            patch.object(progress.evaluation, '_factory', factory), \
                            patch.object(progress, 'run_shared_cell', reuse), \
                            patch.object(progress, 'read_shared_cell', read), \
                            patch.object(progress, 'read_shared_start', start):
                        with self.assertRaisesRegex(ValueError, pattern):
                            call()
                        for mock in (factory, reuse, read, start):
                            mock.assert_not_called()

    def test_staged_progress_refuses_each_run_declaration_key_alone(self):
        for key, value in _run_sides().items():
            with self.subTest(key=key):
                self.refused(f'^staged progress evaluation: the run declaration declares {key}, ',
                             declaration={key: value})

    def test_staged_progress_refuses_a_declared_runtime_alone(self):
        for key, value in RUNTIME_SIDES.items():
            with self.subTest(key=key):
                self.refused(f'^staged progress evaluation: the runtime declares {key}, ', runtime={key: value})

    def test_staged_progress_refuses_each_archive_declaration_alone(self):
        for key, value in _archive_sides().items():
            with self.subTest(key=key):
                self.refused(f'^staged progress evaluation: the actor archive declares {key}, ', archive={key: value})

    def test_staged_reader_refuses_but_the_general_and_owned_readers_are_unchanged(self):
        deferred = deferred_module()
        from pokezero import v5_evaluation as evaluation
        for side in (dict(declaration={'v5_calc_sha256': 'a' * 64}), dict(archive={'set_source': DEC})):
            with self.subTest(side=side), tempfile.TemporaryDirectory() as directory:
                base = Path(directory).resolve()
                dispatch, _, _ = self.milestone(base, **side)
                with self.assertRaisesRegex(ValueError, '^staged progress evaluation: the '):
                    deferred.read_milestone(dispatch, staged_run_root=base/'staged')
                # the same milestone through execute_dispatch's general reader and the evaluator's owned reader: as today
                general = evaluation.Artifact(str(base/'original'/Path(dispatch.path).relative_to(base/'staged')),
                                              dispatch.sha256)
                self.assertEqual(deferred.read_milestone(general).archive_path, base/'original/artifacts/actor.npz')
                self.assertEqual(deferred.read_owned_milestone(dispatch).archive_path, base/'staged/artifacts/actor.npz')

    def test_undeclared_staged_progress_is_unchanged(self):
        for archive in (None, {}):   # a non-archive actor file, and an archive whose metadata declares nothing
            for staged in (True, False):
                with self.subTest(archive=archive, staged=staged), tempfile.TemporaryDirectory() as directory:
                    dispatch, protocol, registry = self.milestone(Path(directory).resolve(), staged=staged,
                                                                  archive=archive)
                    request, profile, banks = progress.load_profile(dispatch, protocol)
                    self.assertEqual(request.declared_games, 1_000_000)
                    self.assertEqual(set(banks), set(progress.OPPONENTS))
                    with patch.object(progress, 'read_shared_cell', wraps=progress.read_shared_cell) as read:
                        self.assertEqual(progress.pending_shards(dispatch, protocol, registry)[0]['cells_pending'], 1)
                    read.assert_called()   # past the gate, stored cells are read as before

    def test_undeclared_staged_lane_still_builds_its_actor(self):
        with tempfile.TemporaryDirectory() as directory:
            dispatch, protocol, registry = self.milestone(Path(directory).resolve(), champion=True)
            with patch.object(progress.os, 'sched_setaffinity', create=True), \
                    patch.object(progress.evaluation, '_factory', side_effect=_Stop) as factory, \
                    self.assertRaises(_Stop):
                progress._evaluate_lane(dispatch, protocol, 'max_damage', registry, [0], [0, 1, 2, 3])
            factory.assert_called_once()


def deferred_module():
    from pokezero import v5_deferred_evaluation
    return v5_deferred_evaluation


if __name__ == '__main__':
    unittest.main()
