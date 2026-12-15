"""Observation parity runner: pure rules (eligibility, Stage 1, classes, parity summaries, routed identities, the
witness literal law prior) and, with a simulator, the disclosed percent-HP display setting.

Nightly only (docs/ci.md): the simulator test starts two bridge processes.
"""
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from types import SimpleNamespace as NS

import numpy as np

from gpu_engine import observation_parity_gate as G

ROOT = Path(__file__).resolve().parents[1]
NODE = os.environ.get('NODE') or shutil.which('node')
POOL = os.environ.get('POKEZERO_GPU_TEAM_POOL')
ENGINE_ROOT = os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT')


def sim(requested=True, wait=False, force=False, legal=('move:tackle',)):
    kind = 'wait' if wait else 'force_switch' if force else 'active' if requested else 'none'
    return dict(requested=requested, wait=wait, force_switch=force, kind=kind, legal=list(legal),
                legal_engine=sorted(legal))


def dev(requested=True, trainable=None, opponent=None, hidden=False, kind='ordinary', legal=('move:tackle',), rows=None):
    return dict(requested=requested, valid=requested, trainable=requested if trainable is None else trainable,
                opponent_mask=requested if opponent is None else opponent, hidden_mask_any=hidden,
                rows_emitted=int(requested) if rows is None else rows, kind=kind, legal=sorted(legal), error=0)


class EligibilityTests(unittest.TestCase):
    def test_rules_from_the_bound_row(self):
        self.assertEqual(G.eligible_steps(dict(status='MATCHED_TERMINAL', request_steps=40)), (40, None))
        self.assertEqual(G.eligible_steps(dict(status='REQUEST_CAP', request_steps=1000)), (1000, None))
        self.assertEqual(G.eligible_steps(dict(status='STATE_MISMATCH', request_steps=12, mismatch_step=11)),
                         (12, 'STATE_MISMATCH'))
        self.assertEqual(G.eligible_steps(dict(status='LEGAL_ACTION_MISMATCH', request_steps=12, mismatch_step=11)),
                         (11, 'LEGAL_ACTION_MISMATCH'))
        self.assertEqual(G.eligible_steps(dict(status='INITIAL_CONTRACT_MISMATCH', request_steps=0)),
                         (0, 'INITIAL_CONTRACT_MISMATCH'))
        # Turn-cap successor LEGAL_ACTION_MISMATCH keeps step m eligible (m + 1).
        self.assertEqual(G.eligible_steps(dict(status='LEGAL_ACTION_MISMATCH', request_steps=12, mismatch_step=11,
                                               last_step=dict(index=11))), (12, 'LEGAL_ACTION_MISMATCH'))
        # Fatal statuses never shorten the scored prefix.
        for fatal in ('UNRESOLVED_CHANCE_ROLE', 'SHOWDOWN_ERROR', 'UNRESOLVED', 'HARNESS_ERROR'):
            self.assertEqual(G.eligible_steps(dict(status=fatal, request_steps=5, mismatch_step=2)), (5, None))
        # Unknown status fails closed.
        from gpu_engine import a2_runtime_identity as RI
        with self.assertRaises(RI.UnknownUnitStatusError):
            G.eligible_steps(dict(status='MATCHED_BOGUS', request_steps=5))


class Stage1Tests(unittest.TestCase):
    def test_agreement_is_clean(self):
        self.assertEqual(G.stage1(sim(), dev(), 0, True), [])
        self.assertEqual(G.stage1(sim(requested=False), dev(requested=False, legal=()), 0, True), [])

    def test_suspended_seat_training_row_is_caught(self):
        """The known defect: the simulator requests only p1; the training path still builds a row for p2."""
        diffs = G.stage1(sim(requested=False, legal=()), dev(requested=True), 1, True)
        for name in ('requested', 'trainable_on_unrequested_seat', 'learner_row_on_unrequested_seat',
                     'opponent_target_on_unrequested_seat', 'legal_set'):
            self.assertIn(name, diffs)
        # ... and the requested seat's opponent target names the suspended seat's action.
        self.assertIn('opponent_target_on_unrequested_seat', G.stage1(sim(), dev(), 0, False))

    def test_wait_force_kind_and_legal(self):
        self.assertIn('row_on_waiting_seat', G.stage1(sim(requested=False, wait=True, legal=()), dev(), 0, True))
        self.assertIn('force_switch', G.stage1(sim(force=True), dev(kind='ordinary'), 0, True))
        self.assertIn('request_kind', G.stage1(sim(), dev(kind='no_legal'), 0, True))
        self.assertIn('legal_set', G.stage1(sim(legal=('move:a', 'move:b')), dev(legal=('move:a',)), 0, True))
        self.assertIn('hidden_target_on_unrequested_seat',
                      G.stage1(sim(requested=False, legal=()), dev(requested=False, hidden=True, legal=()), 0, True))


class ClassTests(unittest.TestCase):
    def test_precedence(self):
        args = dict(identity_ok=True, eligible=True, stage1_diffs=[], sim_requested=True, dev=dev(),
                    w=({'x': 1}, None), p_refused=False)
        self.assertEqual(G.classify(**args), 'COMPARED')
        self.assertEqual(G.classify(**dict(args, identity_ok=False)), 'GAME_IDENTITY_REFUSED')
        self.assertEqual(G.classify(**dict(args, eligible=False)), 'POST_DIVERGENCE')
        self.assertEqual(G.classify(**dict(args, stage1_diffs=['requested'])), 'OWNERSHIP_DIFF')
        self.assertEqual(G.classify(**dict(args, sim_requested=False, dev=dev(requested=False))), 'NOT_REQUESTED_BOTH')
        self.assertEqual(G.classify(**dict(args, dev=dict(dev(), error=4))), 'D_ERROR')
        self.assertEqual(G.classify(**dict(args, w=(None, {'reason': 'x'}))), 'W_REFUSED')
        self.assertEqual(G.classify(**dict(args, p_refused=True)), 'P_REFUSED')


def view(**changes):
    out = dict(numeric_features=np.zeros((29, 132), np.float32), categorical_ids=np.zeros((29, 41), np.int32),
               token_type_ids=np.zeros(29, np.int32), attention_mask=np.ones(29, bool),
               legal_action_mask=np.zeros(9, bool), switch_targets=np.full(5, -1, np.int32))
    out.update(changes)
    return out


class ParityTests(unittest.TestCase):
    def test_exact_except_one_ulp_on_cumulative_writers(self):
        from gpu_engine.encoder_parity_policy import cumulative_columns
        column = next(iter(cumulative_columns()))
        a, b = view(), view()
        a['numeric_features'][3, column] = np.float32(0.5)
        b['numeric_features'][3, column] = np.nextafter(np.float32(0.5), np.float32(1))
        self.assertEqual(G.first_diffs(a, b), ([], 0))
        b['numeric_features'][3, 0] = 1e-7
        diffs, n = G.first_diffs(a, b)
        self.assertEqual(n, 1)
        self.assertEqual((diffs[0]['field'], diffs[0]['token'], diffs[0]['column']), ('numeric_features', 3, 0))
        summary = G.parity_summary(diffs)
        self.assertEqual(set(summary), set(G.PARITY_FAMILIES))
        self.assertIsNotNone(summary['numeric_features'])
        self.assertIsNone(summary['categorical_ids'])

    def test_raw_switch_coordinates_are_not_compared_but_routed_identity_is(self):
        request = {'side': {'pokemon': [dict(details='Snorlax, L80'), dict(details='Starmie, L80'),
                                         dict(details='Blissey')]}}
        state = dict(species=np.asarray([[[1, 2, 3, 0, 0, 0], [0] * 6]]))
        vocab = dict(species=['_none', 'snorlax', 'starmie', 'blissey'])
        d = view(legal_action_mask=np.asarray([0, 0, 0, 0, 1, 0, 0, 0, 0], bool), switch_targets=np.asarray([1, 2, 3, 4, 5]))
        w = view(legal_action_mask=d['legal_action_mask'], switch_targets=np.asarray([1, 2, -1, -1, -1]))
        self.assertEqual(G.first_diffs(d, w), ([], 0))
        self.assertIsNone(G.routed_switch_diff(d, w, request, state, 0, vocab))
        w['switch_targets'] = np.asarray([2, 1, -1, -1, -1])
        diff = G.routed_switch_diff(d, w, request, state, 0, vocab)
        self.assertEqual((diff['family'], diff['d'], diff['w']), ('switch_routing', 'starmie', 'blissey'))

    def test_lane_identities(self):
        request = {'active': [{'moves': [dict(id='tackle'), dict(id='hiddenpowerfire70')]}],
                   'side': {'pokemon': [dict(details='Snorlax'), dict(details='Starmie')]}}
        v = view(legal_action_mask=np.asarray([1, 1, 0, 0, 1, 0, 0, 0, 0], bool), switch_targets=np.asarray([1, -1, -1, -1, -1]))
        self.assertEqual(G.lane_identities(v, request, lambda t: ['snorlax', 'starmie'][t]),
                         ('move:hiddenpower', 'move:tackle', 'switch:starmie'))


class OrderedProjectionTests(unittest.TestCase):
    """The channel projection is byte-preserving and ordered: only whole lines under a frozen removal (the |debug|
    kind, and two authored-set literals) are removed; on bridge pairs only |debug| may be removed."""

    def check_projection(self, lines):
        from collections import Counter
        removed = Counter()
        out = G.project_channel(lines, removed)
        self.assertEqual(out, [x for x in lines if G.removal_key(x) is None])
        it = iter(lines)
        for line in out:                      # an ordered subsequence of the input, every kept line byte-identical
            self.assertTrue(any(line == x for x in it))
        self.assertEqual(sum(removed.values()), len(lines) - len(out))
        return out, removed

    def test_frozen_set(self):
        self.assertEqual(G.FROZEN_REMOVAL_KINDS, ('debug',))
        self.assertEqual(len(G.FROZEN_REMOVAL_LINES), 2)
        self.assertEqual(G.BRIDGE_REMOVAL_KINDS, frozenset({'debug'}))
        lines = ['|tier|[Gen 3] Custom Game', '|raw|<div class="infobox">x</div>', '|debug|BP: 40', '|debug|BP: 60',
                 G.FROZEN_REMOVAL_LINES[1], '|move|p1a: A|Splash|p1a: A', '|-nothing', '|-nothing ', '|bigerror|other',
                 '|turn|2', '|win|p1', '|debugx|kept']
        out, removed = self.check_projection(lines)
        self.assertEqual(out, ['|tier|[Gen 3] Custom Game', '|raw|<div class="infobox">x</div>',
                               '|move|p1a: A|Splash|p1a: A', '|-nothing ', '|bigerror|other', '|turn|2', '|win|p1',
                               '|debugx|kept'])
        self.assertEqual(dict(removed), {'debug': 2, 'bigerror_ev_limit': 1, '-nothing': 1})
        # On a bridge pair only the debug kind may be removed: the other two keys refuse the pair.
        self.assertEqual(sorted(set(removed) - G.BRIDGE_REMOVAL_KINDS), ['-nothing', 'bigerror_ev_limit'])
        _, debug_only = self.check_projection(['|debug|x', '|turn|1', '|debug|y'])
        self.assertEqual(set(debug_only) - G.BRIDGE_REMOVAL_KINDS, set())

    def test_every_committed_scenario_script_line_projects(self):
        """Every literal line authored in a committed scenario (expected simulator lines) projects as the ordered
        projection; the simulator transcripts themselves are projected and counted at run time by the runner."""
        for directory in G.WITNESS_DIRS:
            for path in sorted((ROOT / 'gpu_engine' / directory).glob('*.json')):
                try:
                    document = json.loads(path.read_text())
                except ValueError:
                    continue
                if not isinstance(document, dict):
                    continue
                for lines in (document.get('showdown_lines') or {}).values():
                    self.check_projection(list(lines))


class ParityTests(unittest.TestCase):
    def test_exact_except_one_ulp_on_cumulative_writers(self):
        from gpu_engine.encoder_parity_policy import cumulative_columns
        column = next(iter(cumulative_columns()))
        a, b = view(), view()
        a['numeric_features'][3, column] = np.float32(0.5)
        b['numeric_features'][3, column] = np.nextafter(np.float32(0.5), np.float32(1))
        self.assertEqual(G.first_diffs(a, b), ([], 0))
        b['numeric_features'][3, 0] = 1e-7
        diffs, n = G.first_diffs(a, b)
        self.assertEqual(n, 1)
        self.assertEqual((diffs[0]['field'], diffs[0]['token'], diffs[0]['column']), ('numeric_features', 3, 0))
        summary = G.parity_summary(diffs)
        self.assertEqual(set(summary), set(G.PARITY_FAMILIES))
        self.assertIsNotNone(summary['numeric_features'])
        self.assertIsNone(summary['categorical_ids'])

    def test_raw_switch_coordinates_are_not_compared_but_routed_identity_is(self):
        request = {'side': {'pokemon': [dict(details='Snorlax, L80'), dict(details='Starmie, L80'),
                                         dict(details='Blissey')]}}
        state = dict(species=np.asarray([[[1, 2, 3, 0, 0, 0], [0] * 6]]))
        vocab = dict(species=['_none', 'snorlax', 'starmie', 'blissey'])
        d = view(legal_action_mask=np.asarray([0, 0, 0, 0, 1, 0, 0, 0, 0], bool), switch_targets=np.asarray([1, 2, 3, 4, 5]))
        w = view(legal_action_mask=d['legal_action_mask'], switch_targets=np.asarray([1, 2, -1, -1, -1]))
        self.assertEqual(G.first_diffs(d, w), ([], 0))
        self.assertIsNone(G.routed_switch_diff(d, w, request, state, 0, vocab))
        w['switch_targets'] = np.asarray([2, 1, -1, -1, -1])
        diff = G.routed_switch_diff(d, w, request, state, 0, vocab)
        self.assertEqual((diff['family'], diff['d'], diff['w']), ('switch_routing', 'starmie', 'blissey'))

    def test_lane_identities(self):
        request = {'active': [{'moves': [dict(id='tackle'), dict(id='hiddenpowerfire70')]}],
                   'side': {'pokemon': [dict(details='Snorlax'), dict(details='Starmie')]}}
        v = view(legal_action_mask=np.asarray([1, 1, 0, 0, 1, 0, 0, 0, 0], bool), switch_targets=np.asarray([1, -1, -1, -1, -1]))
        self.assertEqual(G.lane_identities(v, request, lambda t: ['snorlax', 'starmie'][t]),
                         ('move:hiddenpower', 'move:tackle', 'switch:starmie'))


class OrderedProjectionTests(unittest.TestCase):
    """The channel projection is byte-preserving and ordered: only whole lines under a frozen removal (the |debug|
    kind, and two authored-set literals) are removed; on bridge pairs only |debug| may be removed."""

    def check_projection(self, lines):
        from collections import Counter
        removed = Counter()
        out = G.project_channel(lines, removed)
        self.assertEqual(out, [x for x in lines if G.removal_key(x) is None])
        it = iter(lines)
        for line in out:                      # an ordered subsequence of the input, every kept line byte-identical
            self.assertTrue(any(line == x for x in it))
        self.assertEqual(sum(removed.values()), len(lines) - len(out))
        return out, removed

    def test_frozen_set(self):
        self.assertEqual(G.FROZEN_REMOVAL_KINDS, ('debug',))
        self.assertEqual(len(G.FROZEN_REMOVAL_LINES), 2)
        self.assertEqual(G.BRIDGE_REMOVAL_KINDS, frozenset({'debug'}))
        lines = ['|tier|[Gen 3] Custom Game', '|raw|<div class="infobox">x</div>', '|debug|BP: 40', '|debug|BP: 60',
                 G.FROZEN_REMOVAL_LINES[1], '|move|p1a: A|Splash|p1a: A', '|-nothing', '|-nothing ', '|bigerror|other',
                 '|turn|2', '|win|p1', '|debugx|kept']
        out, removed = self.check_projection(lines)
        self.assertEqual(out, ['|tier|[Gen 3] Custom Game', '|raw|<div class="infobox">x</div>',
                               '|move|p1a: A|Splash|p1a: A', '|-nothing ', '|bigerror|other', '|turn|2', '|win|p1',
                               '|debugx|kept'])
        self.assertEqual(dict(removed), {'debug': 2, 'bigerror_ev_limit': 1, '-nothing': 1})
        # On a bridge pair only the debug kind may be removed: the other two keys refuse the pair.
        self.assertEqual(sorted(set(removed) - G.BRIDGE_REMOVAL_KINDS), ['-nothing', 'bigerror_ev_limit'])
        _, debug_only = self.check_projection(['|debug|x', '|turn|1', '|debug|y'])
        self.assertEqual(set(debug_only) - G.BRIDGE_REMOVAL_KINDS, set())

    def test_every_committed_scenario_script_line_projects(self):
        """Every literal line authored in a committed scenario (expected simulator lines) projects as the ordered
        projection; the simulator transcripts themselves are projected and counted at run time by the runner."""
        for directory in G.WITNESS_DIRS:
            for path in sorted((ROOT / 'gpu_engine' / directory).glob('*.json')):
                try:
                    document = json.loads(path.read_text())
                except ValueError:
                    continue
                if not isinstance(document, dict):
                    continue
                for lines in (document.get('showdown_lines') or {}).values():
                    self.check_projection(list(lines))


class WitnessLawPriorTests(unittest.TestCase):
    def test_uniform_over_authored_variants_and_hashed(self):
        source = NS(universes={'snorlax': NS(species='Snorlax', variants=(1, 2, 3)), 'starmie': NS(species='Starmie', variants=(1,))})
        prior, sha = G.a2_witness_law_prior(source)
        self.assertEqual(prior['snorlax'], (Fraction(1, 3),) * 3)
        self.assertEqual(prior['starmie'], (Fraction(1, 1),))
        self.assertEqual(G.a2_witness_law_prior(source)[1], sha)
        self.assertRegex(sha, '^[0-9a-f]{64}$')


class RecipeTests(unittest.TestCase):
    def test_every_key_required(self):
        with tempfile.TemporaryDirectory() as d:
            vocab = Path(d) / 'v.json';vocab.write_text('{}')
            import hashlib
            good = dict(self_moves=True, set_posterior_law=3, learner='selfplay',
                        category_vocabulary=dict(path=str(vocab), sha256=hashlib.sha256(b'{}').hexdigest()))
            path = Path(d) / 'r.json'
            path.write_text(json.dumps(good))
            self.assertEqual(G.load_recipe(path)['set_posterior_law'], 3)
            for bad in (dict(good, extra=1), {k: v for k, v in good.items() if k != 'learner'},
                        dict(good, set_posterior_law=True), dict(good, learner='both'),
                        dict(good, category_vocabulary=dict(path=str(vocab), sha256='0' * 64))):
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    G.load_recipe(path)
            self.assertEqual(G.learner_mask(dict(learner='historical_p2')), (False, True))


@unittest.skipUnless(NODE and POOL and ENGINE_ROOT, 'requires node, POKEZERO_GPU_TEAM_POOL and the engine simulator')
class PercentHpDisplayTests(unittest.TestCase):
    """The one disclosed harness setting (percent_hp_prelude) changes the HP display in the log only: with it on and
    off, the same game has byte-identical serialized battle state apart from the log, the same requests and the same
    PRNG state at every boundary."""

    def test_display_only(self):
        from pokezero.env import BattleStartOverride
        from gpu_engine import fidelity as F
        with np.load(POOL, allow_pickle=False) as archive:
            metadata = json.loads(archive['metadata_utf8'].tobytes())
            pool = {k: archive[k] for k in archive.files if k != 'metadata_utf8'}
        packed, _ = F.reconstruct(pool, metadata, Path(ENGINE_ROOT), NODE, first_game=0, games=1)
        traces = {}
        for percent in (True, False):
            with tempfile.TemporaryDirectory() as folder:
                warm = G.open_env(folder, Path(ENGINE_ROOT), NODE, percent_hp=percent)
                env = warm[4]
                try:
                    env.reset_with_start_override(seed=670000003, start_override=BattleStartOverride(
                        player_teams={'p1': packed[0]['packed'], 'p2': packed[1]['packed']},
                        format_id=G.SLEEP_CLAUSE_FORMAT, observation_format_id='gen3customgame'))
                    trace, logs = [], []
                    for _ in range(12):
                        snap = env.snapshot().bridge_snapshot
                        battle = dict(snap['battle'])
                        logs.append(battle.pop('log', []))
                        trace.append(json.dumps(dict(battle=battle, requests=snap.get('boundaryRequests')), sort_keys=True))
                        players = env.requested_players()
                        if not players or env.terminal() is not None:
                            break
                        env.step({p: next(i for i, ok in enumerate(env.legal_actions(p)) if ok) for p in players})
                    traces[percent] = (trace, logs)
                finally:
                    env.close()
        self.assertEqual(traces[True][0], traces[False][0])
        self.assertNotEqual(traces[True][1], traces[False][1])   # the HP display does differ


class DrawnGenderTests(unittest.TestCase):
    def test_authored_kept_unauthored_from_the_simulator_by_stable_index(self):
        battle = {'sides': [
            {'pokemon': [dict(pzIndex=i, gender=g) for i, g in reversed(list(enumerate('NMFNMF')))]},
            {'pokemon': [dict(pzIndex=i, gender=g) for i, g in enumerate(['F', '', 'M', 'N', 'F', 'M'])]}]}
        authored = [[-1, 2, -1, -1, -1, -1], [-1] * 6]
        self.assertEqual(G.drawn_genders(authored, battle), [[0, 2, 2, 0, 1, 2], [2, 0, 1, 0, 2, 1]])
        self.assertEqual(G.drawn_genders(None, battle)[0], [0, 1, 2, 0, 1, 2])


class A1SourceRowTests(unittest.TestCase):
    def test_rows_where_a_bit_is_set_mapped_by_stable_index(self):
        import numpy as np
        volatile = np.zeros((1, 2, 6), np.int32); volatile[0, 0, 2] = G.ATTRACT_BIT
        source = np.full((1, 2, 6), -1, np.int32); source[0, 0, 2] = 4
        # side 1's current order puts stable member 4 at position 0 ('p2a').
        battle = {'sides': [
            {'id': 'p1', 'pokemon': [dict(pzIndex=2, volatiles={'attract': {'source': '[Pokemon:p2a]'}})]
                                    + [dict(pzIndex=i, volatiles={}) for i in (0, 1, 3, 4, 5)]},
            {'id': 'p2', 'pokemon': [dict(pzIndex=i, volatiles={}) for i in (4, 0, 1, 2, 3, 5)]}]}
        rows = G.a1_source_rows('c', 3, dict(volatile=volatile, attract_source=source), battle)
        self.assertEqual(rows, [dict(schema='pokezero.a2.a1_source.v1', case='c', step=3, side=0, physical=2,
                                     engine_source=4, sim_source=4, bit=True)])
        self.assertEqual(G.a1_source_rows('c', 3, dict(volatile=np.zeros((1, 2, 6), np.int32)), battle)[0]['bit'], False)
        self.assertEqual(G.a1_source_rows('c', 3, dict(volatile=np.zeros((1, 2, 6), np.int32)),
                                          {'sides': [{'id': 'p1', 'pokemon': []}, {'id': 'p2', 'pokemon': []}]}), [])


class ManifestCopyTests(unittest.TestCase):
    """gpu_engine/a2_manifest.py is a byte copy of the readout-manifest helper on its owning branch at c9033f24;
    the two must not drift before integration."""
    PINNED_SHA256 = 'c2f6b3c3b46f7cc5db0050e800a6289836d0594651daf8901ef481bcebdc8815'

    def test_copy_is_the_pinned_file(self):
        import hashlib
        data = (ROOT / 'gpu_engine' / 'a2_manifest.py').read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), self.PINNED_SHA256)


class PythonViewCopyTests(unittest.TestCase):
    """gpu_engine/a2_python_view.py and a2_python_constructed.py are byte copies of their owning branch at dd8c2d9b."""
    PINNED_SHA256 = 'f85c44de1257e5dd859cfbde16e8d9a94f09b35fc85302b33b518492b214498f'   # the Python view dd8c2d9b + the lifecycle log 21f14b09 + typed facts (facts_P)
    PINNED_CONSTRUCTED_SHA256 = 'de236e9b49e4ffd6579bb3758de85ecbd55103618087da6eac7a1fc7cd264a9b'

    def test_constructed_copy_is_the_pinned_file(self):
        import hashlib
        data = (ROOT / 'gpu_engine' / 'a2_python_constructed.py').read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), self.PINNED_CONSTRUCTED_SHA256)

    def test_copy_is_the_pinned_file(self):
        import hashlib
        data = (ROOT / 'gpu_engine' / 'a2_python_view.py').read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), self.PINNED_SHA256)


class EarlyExitTests(unittest.TestCase):
    """A run exits non-zero unless every expected unit wrote its complete rows."""

    def units(self, expected):
        return dict(expected=expected, done=0, row_count_mismatches=[], step_limited=[])

    def test_early_return_refuses(self):
        u = self.units(3)
        G.note_unit(u, 'pair:3', dict(request_steps=2, status='MATCHED_TERMINAL'), [None] * 6)
        verdict = G.completeness_verdict(u)
        self.assertFalse(verdict['complete'])
        self.assertIn('UNITS_DONE_1_OF_3', verdict['reasons'])

    def test_nothing_expected_refuses(self):
        self.assertIn('NO_UNITS_EXPECTED', G.completeness_verdict(self.units(0))['reasons'])

    def test_row_accounting_and_stops(self):
        u = self.units(2)
        G.note_unit(u, 'a', dict(request_steps=3, status='SCRIPT_END'), [None] * 8)   # complete: 2*3 + 2
        G.note_unit(u, 'b', dict(request_steps=3, status='STEP_LIMIT'), [None] * 7)
        v = G.completeness_verdict(u)
        self.assertEqual(sorted(v['reasons']), ['ROW_COUNT_MISMATCH', 'STEP_LIMITED'])
        u2 = self.units(1)
        G.note_unit(u2, 'a', dict(request_steps=3, status='SCRIPT_END'), [None] * 8)
        self.assertTrue(G.completeness_verdict(u2)['complete'])
        self.assertFalse(G.completeness_verdict(u2, budget_stop=dict(before_pair=13))['complete'])
        self.assertFalse(G.completeness_verdict(u2, refusal=dict(code='REFUSE_MECHANICS_CHECKOUT'))['complete'])


class HiddenPowerColumnTests(unittest.TestCase):
    """A typed Hidden Power bucket label matches the request's 'hiddenpower' move on the own token."""

    def test_typed_hidden_power_bucket_is_found(self):
        import numpy as np
        from types import SimpleNamespace
        from gpu_engine import a2_facts as F
        c = F._columns()
        tokens = ['species:grumpig', 'move:hiddenpowerfire70', 'move:psychic']
        catalog = SimpleNamespace(vocabulary=SimpleNamespace(tokens=tokens))
        num = np.zeros((29, 132), np.float32); cat = np.zeros((29, 41), np.int32)
        cat[1, c['primary']] = 1
        cat[1, c['move_offset'] + 0] = 2; num[1, c['pp'] + 0] = 0.5; num[1, c['pp_valid'] + 0] = 1.0
        cat[1, c['move_offset'] + 1] = 3; num[1, c['pp'] + 1] = 1.0; num[1, c['pp_valid'] + 1] = 1.0
        view = dict(numeric_features=num, categorical_ids=cat)
        pp, valid, _, _ = F._columns_for(view, catalog, 1, (('hiddenpower', 0), ('psychic', 0)), opponent=False,
                                         item_held_written=False)
        self.assertEqual(pp, (0.5, 1.0))
        self.assertEqual(valid, (True, True))


class VariablePowerLabelTests(unittest.TestCase):
    """Resolved-power request labels (Return / Frustration, typed Hidden Power) map to the base move's PP key."""

    def test_canonical_move(self):
        from gpu_engine import a2_wire as wire
        self.assertEqual(wire.canonical_move('return102'), 'return')
        self.assertEqual(wire.canonical_move('Return 102'), 'return')
        self.assertEqual(wire.canonical_move('frustration45'), 'frustration')
        self.assertEqual(wire.canonical_move('hiddenpowerfire70'), 'hiddenpower')
        self.assertEqual(wire.canonical_move('returnx'), 'returnx')

    def test_resolved_return_bucket_is_found(self):
        import numpy as np
        from types import SimpleNamespace
        from gpu_engine import a2_facts as F
        c = F._columns()
        tokens = ['species:snorlax', 'move:return', 'move:bodyslam']
        catalog = SimpleNamespace(vocabulary=SimpleNamespace(tokens=tokens))
        num = np.zeros((29, 132), np.float32); cat = np.zeros((29, 41), np.int32)
        cat[1, c['primary']] = 1
        cat[1, c['move_offset'] + 0] = 2; num[1, c['pp'] + 0] = 0.75; num[1, c['pp_valid'] + 0] = 1.0
        cat[1, c['move_offset'] + 1] = 3; num[1, c['pp'] + 1] = 1.0; num[1, c['pp_valid'] + 1] = 1.0
        view = dict(numeric_features=num, categorical_ids=cat)
        from gpu_engine import a2_wire as wire
        moves = ((wire.canonical_move('return102'), 0), ('bodyslam', 0))
        pp, valid, _, _ = F._columns_for(view, catalog, 1, moves, opponent=False, item_held_written=False)
        self.assertEqual(pp, (0.75, 1.0))
        self.assertEqual(valid, (True, True))


class DigestTests(unittest.TestCase):
    def test_canonical_leaves(self):
        import hashlib
        import numpy as np
        from gpu_engine import a2_digest as D
        a = np.arange(6, dtype=np.int32).reshape(2, 3)
        want = hashlib.sha256()
        want.update(b"/x|<i4|(2, 3)|"); want.update(a.tobytes())
        self.assertEqual(D.leaves_digest({'x': a}), want.hexdigest())
        # key order, nesting, dtype and shape all enter
        self.assertEqual(D.leaves_digest({'b': a, 'a': a}), D.leaves_digest({'a': a, 'b': a}))
        self.assertNotEqual(D.leaves_digest({'x': a}), D.leaves_digest({'x': a.astype(np.int64)}))
        self.assertNotEqual(D.leaves_digest({'x': a}), D.leaves_digest({'x': a.reshape(3, 2)}))
        self.assertEqual(D.leaves_digest({'n': {'x': a}}), D.leaves_digest({'n': {'x': a.copy()}}))


class BackendViewTests(unittest.TestCase):
    """W's view comes from the production backend's own encode path, never the adapter called directly."""

    def test_view_goes_through_backend_encode(self):
        import numpy as np
        from types import SimpleNamespace
        from gpu_engine import device_protocol_reference as DPR
        calls = dict(backend=0, adapter_direct=0)
        capture = SimpleNamespace(calls=0, captured=None, catalog=SimpleNamespace(masks=SimpleNamespace(set_posterior_law=None)))

        class Adapter:
            battle_id, stream_ids, last_law_inputs = 'b', np.asarray([7]), None
            def encode(self, packet, owner_side):
                calls['adapter_direct'] += 1      # only the backend may reach this
                capture.calls += 1
                capture.captured = ('state', 'encoded', owner_side, None)

        adapter = Adapter()

        class Backend:
            contract = SimpleNamespace(namespace='ns')
            owner, terminal_lifecycle_line = 'p1', None
            def __init__(self):
                self.adapter = adapter
            def ingest(self, lines):
                pass
            def encode(self, snapshot):
                calls['backend'] += 1
                calls['adapter_direct'] -= 1      # the backend's own call does not count as a bypass
                self.adapter.encode(None, owner_side=0)
                return {}, (1, 2, -1, -1, -1)

        def append(encoded, state, side):
            arr = lambda *shape: np.zeros((1,) + shape)
            return SimpleNamespace(numeric_features=arr(29, 132), categorical_ids=arr(29, 41), token_type_ids=arr(29),
                                   attention_mask=arr(29), legal_action_mask=arr(9),
                                   switch_targets=np.asarray([[1, 2, -1, -1, -1]]), admitted=np.asarray([True]))

        ref = DPR.BackendReference(Backend(), capture, append, 0)
        ref.request = {'side': {}}
        ref.request_line = '|request|{}'
        arrays, refusal = ref.view()
        self.assertIsNone(refusal)
        self.assertEqual(calls['backend'], 1)
        self.assertEqual(calls['adapter_direct'], 0)
        self.assertEqual(ref.backend_encodes, 1)


class ProcessIsolationTests(unittest.TestCase):
    """Custom-set witness readers and declared-source readers never share a process."""

    def test_second_kind_refuses(self):
        from unittest import mock

        saved = dict(G._PROCESS)
        try:
            G._PROCESS.update(kind=None, identity=None)
            with mock.patch.object(G, '_registry_sizes', return_value={'device_set_posterior_SOURCES': 0}):
                identity = G.isolate_process('literal')
                self.assertEqual(identity['kind'], 'literal')
                with self.assertRaises(SystemExit) as caught:
                    G.isolate_process('declared')
            self.assertIn('REFUSE_PROCESS_ISOLATION', str(caught.exception))
        finally:
            G._PROCESS.clear(); G._PROCESS.update(saved)

    def test_populated_registries_refuse(self):
        from unittest import mock

        saved = dict(G._PROCESS)
        try:
            G._PROCESS.update(kind=None, identity=None)
            with mock.patch.object(G, '_registry_sizes', return_value={'device_set_posterior_SOURCES': 2}):
                with self.assertRaises(SystemExit):
                    G.isolate_process('declared')
        finally:
            G._PROCESS.clear(); G._PROCESS.update(saved)


class TrainerBridgeArgsTests(unittest.TestCase):
    """The three-way bridge's readout fails if any collector argument differs from the registered launch command."""

    def record(self, argv, **init):
        import hashlib, json
        return dict(
            argv=list(argv),
            argv_sha256=hashlib.sha256(json.dumps(argv, separators=(',', ':')).encode()).hexdigest(),
            shard=dict(rank=0, world=4),
            init_kwargs=dict(dict(lanes=2048, calc_gate=4, skip_dead_actors=True,
                                  max_requests=4096, rows_per_game=256,
                                  layout_counts=[1000.0, 250.0, 250.0]), **init),
            init_positional=5,
            init_array_sha256=['a' * 64, 'b' * 64],
            roster=dict(games=5000, groups=65, actors=['actor0']),
            levels=[2048, 512, 128],
            emit_frames=False,
            donate=True,
            chunk_steps=8,
            tree_sha256=['c' * 64],
        )

    def test_matching_record_passes_and_any_difference_fails(self):
        from gpu_engine import a2_trainer_bridge as B
        argv = ['--lanes', '2048', '--v5-calc-live-gate', '4', '--collector-skip-dead-actors']
        trainer_rec = self.record(argv)
        self.assertTrue(B.check_args(self.record(argv), argv, trainer_rec))
        with self.assertRaises(ValueError):
            B.check_args(self.record(argv), argv)
        with self.assertRaises(ValueError):
            B.check_args(self.record(argv, lanes=1024), argv, trainer_rec)
        with self.assertRaises(ValueError):
            B.check_args(self.record(argv, calc_gate=2), argv, trainer_rec)
        with self.assertRaises(ValueError):
            B.check_args(self.record(argv), argv + ['--loop-telemetry'], trainer_rec)
        bad = self.record(argv); bad['emit_frames'] = True
        with self.assertRaises(ValueError):
            B.check_args(bad, argv, trainer_rec)


class RosterTests(unittest.TestCase):
    """The bridge replays exactly the registered roster's bridge subset; its address sha recomputes from the law."""

    def test_registered_bridge_subset_sha(self):
        subset = [p for p in range(40000) if p % 10 == 3]
        self.assertEqual(G.roster_addresses_sha256(subset),
                         'dddf936596c285d19c2c59204126c4f297e5dc0efdfb7cfaaf7aacb5f3cac142')

    def test_roster_file_binding(self):
        import hashlib, json, tempfile
        from pathlib import Path
        subset = [p for p in range(40) if p % 10 == 3]
        doc = dict(first_game=0, games=40, bridge=dict(rule='p % 10 == 3', pairs=len(subset),
                                                       addresses_sha256=G.roster_addresses_sha256(subset)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'roster.json'); path.write_text(json.dumps(doc))
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            saved = dict(G.ROSTER)
            try:
                self.assertEqual(G.load_roster(path, sha), subset)
                self.assertEqual(G._bridge_pairs('roster'), subset)
                with self.assertRaises(SystemExit):
                    G._bridge_pairs('43,53')
                with self.assertRaises(SystemExit):
                    G.load_roster(path, '0' * 64)
            finally:
                G.ROSTER.clear(); G.ROSTER.update(saved)


class WitnessSetsOutsideTests(unittest.TestCase):
    """--witness-source declared refuses a witness whose authored species the declared source lacks."""

    def test_species_outside(self):
        from types import SimpleNamespace
        source = SimpleNamespace(universes={'skarmory': None, 'gengar': None})
        scenarios = [dict(move='x', teams=[[dict(species='Skarmory')], [dict(species='Gengar'), dict(species='Mew')]])]
        self.assertEqual(G.witness_sets_outside(scenarios, source), [('x', 'mew')])

    def test_variant_id_required(self):
        """Every randbat-legal set names its census row; a missing or empty variant_id is listed (and refuses)."""
        scenarios = [dict(move='x', teams=[[dict(species='Skarmory', variant_id='skarmory-0')],
                                           [dict(species='Gengar', variant_id=''), dict(species='Mew')]])]
        self.assertEqual(G.sets_without_variant_id(scenarios), [('x', 1, 0), ('x', 1, 1)])
        scenarios[0]['teams'][1] = [dict(species='Gengar', variant_id='gengar-2')]
        self.assertEqual(G.sets_without_variant_id(scenarios), [])


class LawDependentCellsTests(unittest.TestCase):
    """The registered 51-cell P law-dependent list applies to P/W on law-3 runs only."""

    def test_law3_only(self):
        saved = dict(G._LAWDEP)
        try:
            rec = G.load_lawdep(dict(set_posterior_law=3))
            self.assertEqual(rec['count'], 51)
            self.assertTrue(rec['sha256'].startswith('7a830c8f'))
            self.assertTrue(G.lawdep_skips(dict(field='numeric_features', token=7, column=43)))
            self.assertFalse(G.lawdep_skips(dict(field='numeric_features', token=7, column=26)))   # WAKE_KNOWN stays
            self.assertFalse(G.lawdep_skips(dict(field='numeric_features', token=7, column=120)))  # ITEM_HELD stays
            self.assertFalse(G.lawdep_skips(dict(field='numeric_features', token=1, column=43)))   # own token
            self.assertIsNone(G.load_lawdep(dict(set_posterior_law=None)))
            self.assertFalse(G.lawdep_skips(dict(field='numeric_features', token=7, column=43)))
        finally:
            G._LAWDEP.clear(); G._LAWDEP.update(saved)


class StageErrorFilterTests(unittest.TestCase):
    """A planted traceback survives the job's error cap under heavy CUDA warning noise."""

    def test_planted_traceback_survives_noise(self):
        from gpu_engine import a2_concurrency_job as J
        noise = ('W1214 23:35:29.419092 11769 cuda_device_allocator.cc:169] [0] VMM cuMemCreate with FABRIC+POSIX_FD '
                 'handle types failed: INTERNAL: CUDA error\n=== Source Location Trace: ===\n'
                 'external/xla+/xla/stream_executor/cuda/cuda_status.cc:50\n; will retry with simpler handle types.\n')
        planted = ('Traceback (most recent call last):\n  File "x.py", line 1, in advance\n'
                   'ValueError: PLANTED step-1 failure\n')
        text = noise * 200 + planted + noise * 200
        out = J.clean_err(text, 2500)
        self.assertTrue(out.startswith('Traceback (most recent call last)'))
        self.assertIn('ValueError: PLANTED step-1 failure', out)
        self.assertNotIn('cuda_device_allocator', out)


class ScriptsShimTests(unittest.TestCase):
    """The registered digests equal the tracked scripts; the start-up check refuses with the scripts absent or changed,
    and passes once the staged copies are restored."""

    def test_manifest_equals_tracked_files(self):
        import hashlib
        from gpu_engine import a2_scripts_shim as S
        reg = S.manifest()
        self.assertEqual(sorted(reg), sorted(p.name for p in (ROOT / 'scripts').glob('battle_bridge*.mjs')))
        for name, sha in reg.items():
            self.assertEqual(hashlib.sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest(), sha)
        self.assertIn('scripts/battle_bridge.mjs', S.bridge_modules(ROOT))
        S.check(ROOT)

    def test_check_refuses_absent_then_restore_passes(self):
        import shutil, tempfile
        from pathlib import Path
        from gpu_engine import a2_scripts_shim as S
        with tempfile.TemporaryDirectory() as tmp:
            tree, staged = Path(tmp, 'tree'), Path(tmp, 'staged')
            (tree / 'gpu_engine').mkdir(parents=True)
            shutil.copyfile(ROOT / 'gpu_engine' / 'fidelity_bridge.mjs', tree / 'gpu_engine' / 'fidelity_bridge.mjs')
            with self.assertRaises(SystemExit):
                S.check(tree)                                  # scripts absent: refuses
            staged.mkdir()
            for p in (ROOT / 'scripts').glob('battle_bridge*.mjs'):
                shutil.copyfile(p, staged / p.name)
            rec = S.prepare(tree, staged)
            self.assertTrue(all(f['action'] == 'restored' for f in rec['restore']['files'].values()))
            (tree / 'scripts' / 'battle_bridge_reference_rest.mjs').write_text('changed')
            with self.assertRaises(SystemExit):
                S.check(tree)                                  # a changed module: refuses


if __name__ == '__main__':
    unittest.main()


class LiteralSourceIsolationTests(unittest.TestCase):
    """Registered ruling: the literal source is built with the uncached dex loader, the readers' isolation check stays
    unconditional, and source and readers must come from the same checkout and dex content (nightly)."""

    def setUp(self):
        import pokezero.dex as D
        self.D = D
        self.saved_process = dict(G._PROCESS)
        self.saved_build = dict(G._LITERAL_SOURCE_BUILD)
        self.saved_cache = dict(D._DEX_CACHE)

    def tearDown(self):
        G._PROCESS.clear(); G._PROCESS.update(self.saved_process)
        G._LITERAL_SOURCE_BUILD.clear(); G._LITERAL_SOURCE_BUILD.update(self.saved_build)
        self.D._DEX_CACHE.clear(); self.D._DEX_CACHE.update(self.saved_cache)

    def fake_dex(self, extra=None):
        return self.D.ShowdownDex(moves={'tackle': NS(power=35)}, species={'ditto': NS(base=48), **(extra or {})},
                                  type_chart={'Normal': {'Ghost': 0}})

    def test_registry_populated_before_literal_readers_still_refuses(self):
        G._PROCESS.update(kind=None, identity=None)
        self.D._DEX_CACHE.clear()
        self.D._DEX_CACHE[Path('/somewhere')] = self.fake_dex()
        with self.assertRaises(SystemExit) as raised:
            G.isolate_process('literal')
        self.assertIn('REFUSE_PROCESS_ISOLATION', str(raised.exception))

    def test_source_build_leaves_the_dex_cache_empty(self):
        import gpu_engine.effect_probe_device as dev
        self.D._DEX_CACHE.clear()
        loads = []
        orig = (self.D.load_showdown_dex, dev.literal_source)
        self.D.load_showdown_dex = lambda root: loads.append(root) or self.fake_dex()
        dev.literal_source = lambda sets, dex: NS(sets=sets, dex=dex)
        try:
            showdown = NS(ask=lambda **kw: {'sets': [['ditto']]})
            G.witness_catalog_source([{'teams': [['ditto'], ['ditto']]}], showdown, '/tmp')
        finally:
            self.D.load_showdown_dex, dev.literal_source = orig
        self.assertEqual(len(loads), 1)
        self.assertEqual(dict(self.D._DEX_CACHE), {})
        self.assertEqual(G._LITERAL_SOURCE_BUILD['root'], str(Path('/tmp').resolve()))

    def test_checkout_or_dex_mismatch_refuses(self):
        dex = self.fake_dex()
        G._LITERAL_SOURCE_BUILD.update(root=str(Path('/tmp').resolve()), dex_sha256=G.dex_digest(dex))
        self.assertEqual(G.check_literal_checkout('/tmp', dex)['dex_sha256'], G.dex_digest(dex))
        with self.assertRaises(SystemExit):
            G.check_literal_checkout('/var', dex)                          # another checkout
        with self.assertRaises(SystemExit):
            G.check_literal_checkout('/tmp', self.fake_dex({'mew': NS(base=100)}))   # other dex content
        G._LITERAL_SOURCE_BUILD.update(root=None, dex_sha256=None)
        with self.assertRaises(SystemExit):
            G.check_literal_checkout('/tmp', dex)                          # no source built in this process
