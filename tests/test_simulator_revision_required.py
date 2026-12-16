"""The own-PP ledger and the player view name the simulator revision of the wire they replay; none defaults to one.

own_move_states, OwnMoveHistory and normalize_for_player take simulator_revision as a required keyword (None only
where the writer's revision is genuinely unknown, written explicitly). normalize_for_player with a supplied belief
engine refuses an engine that replays another revision than the one the caller names.
"""
import unittest

from pokezero.belief import PublicBattleBeliefEngine
from pokezero.own_moves import OwnMoveHistory, own_move_states
from pokezero.showdown import normalize_for_player, parse_showdown_replay

APRIL = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
DECEMBER = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
LINES = ['|player|p1|Unit|', '|player|p2|Peer|', '|gametype|singles', '|gen|3', '|start',
         '|switch|p1a: Xatu|Xatu, L80|100/100', '|switch|p2a: Absol|Absol, L80|100/100', '|turn|1']


class SimulatorRevisionRequiredTests(unittest.TestCase):
    def test_the_revision_is_a_required_keyword(self):
        replay = parse_showdown_replay(LINES, battle_id='unit')
        with self.assertRaisesRegex(TypeError, 'simulator_revision'):
            normalize_for_player(replay, player_id='p1', configured_showdown_slot='p1')
        with self.assertRaisesRegex(TypeError, 'simulator_revision'):
            OwnMoveHistory(pressure_species=frozenset())
        with self.assertRaisesRegex(TypeError, 'simulator_revision'):
            own_move_states((), {}, maximum_pp=lambda key: 0, pressure_species=frozenset())

    def test_a_belief_engine_of_another_revision_is_refused(self):
        replay = parse_showdown_replay(LINES, battle_id='unit')
        for engine_revision, named in ((APRIL, DECEMBER), (DECEMBER, APRIL), (None, DECEMBER), (DECEMBER, None)):
            with self.subTest(engine=engine_revision, named=named):
                engine = PublicBattleBeliefEngine(simulator_revision=engine_revision)
                with self.assertRaisesRegex(ValueError, 'belief engine replays simulator revision'):
                    normalize_for_player(replay, player_id='p1', configured_showdown_slot='p1',
                                         belief_engine=engine, simulator_revision=named)

    def test_a_belief_engine_of_the_named_revision_is_used(self):
        replay = parse_showdown_replay(LINES, battle_id='unit')
        for revision in (APRIL, DECEMBER):
            with self.subTest(revision=revision):
                engine = PublicBattleBeliefEngine(simulator_revision=revision)
                state = normalize_for_player(replay, player_id='p1', configured_showdown_slot='p1',
                                             belief_engine=engine, simulator_revision=revision)
                self.assertEqual(state.perspective.showdown_slot, 'p1')


class CountedPathRevisionTests(unittest.TestCase):
    """An env that drives a simulator must name its revision: an unreadable checkout refuses to start, by name."""

    def test_an_unreadable_checkout_revision_refuses_by_name(self):
        import tempfile
        from pathlib import Path
        from pokezero.local_showdown import (LocalShowdownError, SIMULATOR_REVISION_UNREADABLE,
                                             require_checkout_simulator_revision)
        with tempfile.TemporaryDirectory() as root:
            for shape in ('no .git', 'bad HEAD'):
                with self.subTest(shape=shape):
                    if shape == 'bad HEAD':
                        (Path(root) / '.git').mkdir(exist_ok=True)
                        (Path(root) / '.git' / 'HEAD').write_text('not a commit\n')
                    with self.assertRaisesRegex(LocalShowdownError, SIMULATOR_REVISION_UNREADABLE + ': unit'):
                        require_checkout_simulator_revision(root, context='unit')

    def test_a_worktree_pointer_git_file_is_followed(self):
        # A linked worktree: root/.git is a "gitdir: <dir>" FILE; HEAD is in that directory, refs in its commondir.
        import tempfile
        from pathlib import Path
        from pokezero.local_showdown import require_checkout_simulator_revision
        with tempfile.TemporaryDirectory() as base:
            repo = Path(base) / 'repo' / '.git'
            worktree = repo / 'worktrees' / 'root'
            worktree.mkdir(parents=True)
            (worktree / 'commondir').write_text('../..\n')
            root = Path(base) / 'root'
            root.mkdir()
            for shape, pointer in (('absolute', str(worktree)), ('relative', '../repo/.git/worktrees/root')):
                with self.subTest(shape=shape):
                    (root / '.git').write_text(f'gitdir: {pointer}\n')
                    (worktree / 'HEAD').write_text(DECEMBER + '\n')
                    self.assertEqual(require_checkout_simulator_revision(root, context='unit'), DECEMBER)
                    # a symbolic HEAD resolved through the common directory's refs
                    (worktree / 'HEAD').write_text('ref: refs/heads/pin\n')
                    (repo / 'refs' / 'heads').mkdir(parents=True, exist_ok=True)
                    (repo / 'refs' / 'heads' / 'pin').write_text(APRIL + '\n')
                    self.assertEqual(require_checkout_simulator_revision(root, context='unit'), APRIL)
            with self.subTest(shape='pointer to a missing directory'):
                (root / '.git').write_text(f'gitdir: {Path(base) / "gone"}\n')
                with self.assertRaisesRegex(Exception, 'SIMULATOR_REVISION_UNREADABLE: unit'):
                    require_checkout_simulator_revision(root, context='unit')

    def test_the_env_refuses_a_root_with_no_git_metadata_by_name(self):
        # The counted path itself: LocalShowdownEnv's revision read on a simulator root with no .git at all.
        import tempfile
        from pokezero import local_showdown
        from pokezero.local_showdown import LocalShowdownError, SIMULATOR_REVISION_UNREADABLE
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(LocalShowdownError,
                                        SIMULATOR_REVISION_UNREADABLE + ': local Showdown env'):
                local_showdown.require_checkout_simulator_revision(root, context='local Showdown env')

    def test_a_readable_checkout_revision_is_returned(self):
        import tempfile
        from pathlib import Path
        from pokezero.local_showdown import require_checkout_simulator_revision
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / '.git').mkdir()
            (Path(root) / '.git' / 'HEAD').write_text(DECEMBER + '\n')
            self.assertEqual(require_checkout_simulator_revision(root, context='unit'), DECEMBER)

    def test_the_configured_simulator_roots_name_their_revision_without_a_git_program(self):
        # The env's simulator roots, read as a machine with no git program reads them: the standard-library reader only.
        # April's root is a plain checkout; December's is a linked worktree (a gitdir file naming the shared repo).
        import os
        import shutil
        from unittest import mock
        from pokezero.local_showdown import require_checkout_simulator_revision
        roots = {APRIL: os.environ.get('POKEZERO_SHOWDOWN_ROOT'), DECEMBER: os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT')}
        if not all(roots.values()):
            self.skipTest('POKEZERO_SHOWDOWN_ROOT and POKEZERO_ENGINE_SHOWDOWN_ROOT name the two simulator checkouts')
        with mock.patch('subprocess.run', side_effect=AssertionError('no process')), \
                mock.patch('subprocess.check_output', side_effect=AssertionError('no process')), \
                mock.patch.object(shutil, 'which', return_value=None):
            for revision, root in roots.items():
                with self.subTest(revision=revision):
                    self.assertEqual(require_checkout_simulator_revision(root, context='unit'), revision)

    def test_a_declared_env_refuses_a_revision_its_verified_record_does_not_hold(self):
        # The declared path's verified record is the authority: a read that disagrees with it refuses by name.
        from unittest import mock
        from pokezero import local_showdown
        from pokezero.declared_binding import VerifiedCheckout
        from pokezero.local_showdown import LocalShowdownError, SIMULATOR_REVISION_UNVERIFIED
        checkout = object()
        with mock.patch.object(VerifiedCheckout, 'identity', return_value={'revision': DECEMBER}) as identity:
            local_showdown._require_verified_revision(DECEMBER, checkout)
            with self.assertRaisesRegex(LocalShowdownError, SIMULATOR_REVISION_UNVERIFIED):
                local_showdown._require_verified_revision(APRIL, checkout)
        identity.assert_called_with(checkout)
        import inspect
        env = inspect.getsource(local_showdown.LocalShowdownEnv)
        self.assertIn('_require_verified_revision(self._simulator_revision, self._declared_checkout)', env)

    def test_the_env_and_the_controlled_game_require_it(self):
        import inspect
        from pokezero import foulplay_bridge, local_showdown
        env = inspect.getsource(local_showdown.LocalShowdownEnv)
        self.assertIn("require_checkout_simulator_revision(self.config.resolved_showdown_root(),", env)
        self.assertNotIn("= checkout_simulator_revision(", env)
        bridge = inspect.getsource(foulplay_bridge)
        self.assertNotIn("simulator_revision=checkout_simulator_revision(", bridge)
        self.assertIn("require_checkout_simulator_revision(config.showdown_root, context='controlled Foul Play game')",
                      bridge)

    def test_the_policy_opponent_view_requires_the_revision(self):
        import inspect
        from pokezero.policy_opponent_view import build_policy_opponent_view
        parameter = inspect.signature(build_policy_opponent_view).parameters['simulator_revision']
        self.assertIs(parameter.default, inspect.Parameter.empty)


class OwningAdapterRevisionTests(unittest.TestCase):
    """The constructor's own transform base reads the owning adapter's admitted revision; an adapter without one refuses."""

    def test_an_adapter_without_a_revision_refuses_by_name(self):
        from types import SimpleNamespace as NS
        from gpu_engine import phase_d_live_worlds as worlds
        for adapter in (NS(), NS(simulator_revision=None)):
            with self.subTest(adapter=adapter), self.assertRaisesRegex(worlds.Refusal, 'OWN_PP_SIMULATOR_REVISION_REQUIRED'):
                worlds._adapter_revision(adapter)
        self.assertEqual(worlds._adapter_revision(NS(simulator_revision=DECEMBER)), DECEMBER)

    def test_from_b2_reads_the_revision_through_it(self):
        import inspect
        from gpu_engine import phase_d_live_worlds as worlds
        source = inspect.getsource(worlds.from_b2)
        self.assertIn('simulator_revision=_adapter_revision(adapter)', source)
        self.assertNotIn("getattr(adapter,'simulator_revision',None)", source)


if __name__ == '__main__':
    unittest.main()
