"""Gate R of the shared set-posterior law (workstream P, PREREG v2 section 2): the rules-and-edges fixtures, the eager
ladder, LOG_Q invariance, and the battles generated on the pinned simulator (scripts/set_posterior_law_fixtures.py;
tests/fixtures/set_posterior_law). Every fixture is folded by the scalar reference under law 3 with the frozen K1 prior."""
from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import unittest

from _showdown_root import requires_showdown, showdown_root_str
from pokezero import set_posterior as SP
from pokezero import set_posterior_law as LAW
from pokezero import set_posterior_reference as R
from pokezero import set_posterior_tables as T
from pokezero.dex import load_showdown_dex_cached, normalize_id
from pokezero.randbat import load_gen3_randbat_source_cached

R5A = Path(__file__).parent / 'fixtures' / 'set_posterior'
BATTLES = Path(__file__).parent / 'fixtures' / 'set_posterior_law'


def r5a(name):
    data = json.loads((R5A / (name + '.json')).read_text())
    if hashlib.sha256(''.join(x + '\n' for x in data['request']['lines']).encode()).hexdigest() != data['prefix_sha256']:
        raise ValueError('fixture prefix changed')
    return data


def battle(name):
    data = json.loads((BATTLES / (name + '.json')).read_text())
    if hashlib.sha256(''.join(x + '\n' for x in data['lines']).encode()).hexdigest() != data['lines_sha256']:
        raise ValueError('battle fixture lines changed')
    return data


def strikes(view):
    return [e for e in view.ledger if e.get('kind') == 'strike']


@requires_showdown('gate R needs the pinned gen3 randbats source and dex')
class GateR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dex = load_showdown_dex_cached(showdown_root_str())
        cls.src = load_gen3_randbat_source_cached(showdown_root_str())
        cls.prior = T.k1_prior(cls.src)

    def ref(self, owner, law=3, format_id='gen3randombattle'):
        return R.Reference(source=self.src, dex=self.dex, prior=self.prior, owner=owner, law=law, format_id=format_id)

    def variants(self, key):
        return self.src.universe_for(key).variants

    def moves(self, key, i):
        return {normalize_id(m) for m in self.variants(key)[i].moves}

    # ------------------------------------------------------------------ helpers on the r5a fixtures

    def idents(self, data, key):
        foe = 'p2' if data['owner'] == 'p1' else 'p1'
        foe_ident = me_ident = None
        for line in data['request']['lines']:
            p = line.split('|')
            if len(p) > 3 and p[1] in ('switch', 'drag', 'replace'):
                if p[2].startswith(foe) and SP.species_key(p[3].split(',')[0]) == key:
                    foe_ident = p[2]
                elif p[2].startswith(data['owner']):
                    me_ident = p[2]
        return foe_ident, me_ident

    def our_hp(self, lines, me):
        """(hp, max) of our active from its last exact condition."""
        for line in reversed(lines):
            p = line.split('|')
            if len(p) > 3 and p[1] in ('switch', 'drag', 'replace', '-damage', '-heal', '-sethp') and p[2] == me:
                hp, maximum = p[4 if p[1] in ('switch', 'drag', 'replace') else 3].split()[0].split('/')
                return int(hp), int(maximum)
        raise ValueError('no condition for our active')

    def narrowing_moves(self, key, keep, among):
        """Moves revealed by the foe that leave exactly `keep` of `among` (source indices) in the hard support."""
        mine = self.moves(key, keep)
        others = [i for i in among if i != keep]
        chosen = []
        for move in sorted(mine):
            if move.startswith('hiddenpower'):
                continue
            if any(move not in self.moves(key, i) for i in others if all(m in self.moves(key, i) for m in chosen)):
                chosen.append(move)
            if not any(all(m in self.moves(key, i) for m in chosen) for i in others):
                return chosen
        return None

    # ------------------------------------------------------------------ rules and edges

    def test_event_time_differs_from_root_time(self):
        """A strike judged at event time over six variants is admitted (loglik LOG_Q[1] on its fits); later reveals
        leave one variant, over which root time would call it single-variant (no edit)."""
        data = r5a('cb_excluded')
        foe, me = self.idents(data, 'snorlax')
        lines = list(data['request']['lines'])
        base = self.ref(data['owner']).fold(lines)['snorlax']
        fits = [i for i, c in enumerate(strikes(base)[0]['counts']) if c > 0]
        keep, reveal = next(((v, m) for v in fits for m in [self.narrowing_moves('snorlax', v, fits)] if m), (None, None))
        self.assertIsNotNone(keep, 'a fitting Snorlax variant that reveals can isolate')
        extended = lines[:-1] + [f'|move|{foe}|{m}|{me}' for m in reveal] + lines[-1:]
        view = self.ref(data['owner']).fold(extended)['snorlax']
        entry = strikes(view)[0]
        self.assertTrue(entry.get('admitted'))
        self.assertGreater(bin(int(entry['support'])).count('1'), 1)
        self.assertEqual([i for i, s in enumerate(view.support) if s], [keep])
        self.assertEqual(view.loglik[keep], LAW.LOG_Q[strikes(base)[0]['counts'][keep]])
        self.assertNotEqual(view.loglik[keep], 0)   # root time (one variant: single-variant) would leave 0

    def test_single_variant_off_model_hit_sets_conflict(self):
        """[S1] A one-variant support is evaluated, never edited; a clean evaluation fitting 0 rolls sets the bit."""
        data = r5a('cb_excluded')
        foe, me = self.idents(data, 'snorlax')
        lines = list(data['request']['lines'])
        base = self.ref(data['owner']).fold(lines)['snorlax']
        fits = [i for i, c in enumerate(strikes(base)[0]['counts']) if c > 0]
        keep, reveal = next(((v, m) for v in fits for m in [self.narrowing_moves('snorlax', v, fits)] if m), (None, None))
        self.assertIsNotNone(keep)
        hp, maximum = self.our_hp(lines, me)
        hit = [f'|move|{foe}|Body Slam|{me}', f'|-damage|{me}|{hp - 1}/{maximum}']
        extended = lines[:-1] + [f'|move|{foe}|{m}|{me}' for m in reveal] + hit + lines[-1:]
        view = self.ref(data['owner']).fold(extended)['snorlax']
        entry = strikes(view)[-1]
        self.assertEqual(entry['reason'], 'single-variant-off-model')
        self.assertTrue(view.conflict)
        self.assertEqual(view.loglik[keep], LAW.LOG_Q[strikes(base)[0]['counts'][keep]])   # unchanged by it

    def eager_candidate(self):
        """(fixture, foe ident, variant, reveal line) on an r5a prefix ending at our move request: the foe's active has an
        evidence-excluded valid variant whose item or ability no support variant carries."""
        for path in sorted(R5A.glob('*.json')):
            data = r5a(path.stem)
            lines = list(data['request']['lines'])
            last = json.loads(lines[-1][len('|request|'):])
            if last.get('forceSwitch') or not last.get('active'):
                continue
            foe = 'p2' if data['owner'] == 'p1' else 'p1'
            active = None
            for line in lines:
                p = line.split('|')
                if len(p) > 3 and p[1] in ('switch', 'drag', 'replace') and p[2].startswith(foe):
                    active = (p[2], SP.species_key(p[3].split(',')[0]))
            views = self.ref(data['owner']).fold(lines)
            if active is None or active[1] not in views:
                continue
            view = views[active[1]]
            variants = self.variants(view.species)
            prior = self.prior[R.canonical_gen3_randbat_species_id(view.species)]
            kept = [i for i, s in enumerate(view.support) if s]
            for v in range(len(variants)):
                if not (view.hard[v] and prior[v] > 0 and not view.evid[v]):
                    continue
                for kind in ('item', 'ability'):
                    value = getattr(variants[v], kind)
                    if value and not any(normalize_id(getattr(variants[i], kind)) == normalize_id(value) for i in kept):
                        return data, active, v, f'|-{kind}|{active[0]}|{value}'
        return None

    def test_eager_ladder_restarts_before_the_next_strike(self):
        """[R3] A reveal contradicting the evidence restarts at once, so the next strike is judged on the restarted
        support; a lazy ladder would still see an empty support and refuse it as no-support. The reveal is an item or
        ability (a second move in the stay would also fire H5)."""
        found = self.eager_candidate()
        self.assertIsNotNone(found, 'an r5a prefix with an evidence-excluded valid variant and a distinguishing reveal')
        data, (foe, key), v, reveal = found
        lines = list(data['request']['lines'])
        me = next(line.split('|')[2] for line in reversed(lines)
                  if line.startswith(('|switch|' + data['owner'], '|drag|' + data['owner'], '|replace|' + data['owner'])))
        hp, maximum = self.our_hp(lines, me)
        move = next(m for m in self.variants(key)[v].moves
                    if self.dex.move_info(normalize_id(m)) is not None and self.dex.move_info(normalize_id(m)).base_power > 0
                    and normalize_id(m) not in SP.FIXED_DAMAGE_MOVES and normalize_id(m) not in SP.MULTI_HIT_MOVES
                    and normalize_id(m) not in SP.CONDITIONAL_POWER_MOVES and not normalize_id(m).startswith('hiddenpower'))
        hit = [f'|move|{foe}|{self.dex.move_info(normalize_id(move)).name}|{me}', f'|-damage|{me}|{hp - 1}/{maximum}']
        view = self.ref(data['owner']).fold(lines[:-1] + [reveal] + hit + lines[-1:])[key]
        kinds = [(e['kind'], e.get('cause') or e.get('reason')) for e in view.ledger]
        restart = kinds.index(('restart', 'contradiction'))
        last = len(kinds) - 1
        self.assertLess(restart, last)
        self.assertEqual(view.ledger[last]['kind'], 'strike')
        self.assertNotEqual(view.ledger[last]['reason'], 'no-support')
        self.assertTrue(view.support[v])
        self.assertEqual(view.mode, 'normal')
        self.assertTrue(view.conflict)

    def test_log_q_is_invariant_under_a_permutation_of_support_preserving_strikes(self):
        data = r5a('cb_excluded')
        lines = tuple(data['request']['lines'])
        ref = self.ref(data['owner'])
        run = R._Run(ref, SP._first_request(lines) or {})
        at = ref._strikes_at(lines)
        for i in range(len(lines)):
            run.step(lines, i, at)
        mon = run.mons['snorlax']
        support = ref._support(mon)
        lanes = [i for i, s in enumerate(support) if s]
        self.assertGreater(len(lanes), 1)
        draws = [tuple((3 * k + 5 * i) % 16 + 1 if i in lanes else 0 for i in range(mon.n)) for k in range(3)]
        def fold(order):
            twin = copy.deepcopy(mon)
            for k in order:
                ref._counts = lambda *a, counts=draws[k], **kw: (None, counts)
                ref._strike(twin, dict(reason=None, line=10_000 + k, move='bodyslam', observation_kind='exact',
                                       posterior_key='snorlax'), run.own_team, 10_000 + k)
            del ref._counts
            return ref._view(twin)
        a, b = fold((0, 1, 2)), fold((2, 0, 1))
        self.assertEqual(a.loglik, b.loglik)
        self.assertEqual(a.support, b.support)
        self.assertEqual(a.weights, b.weights)
        self.assertEqual(a.exact, b.exact)

    def test_floor_keeps_a_lane_thirty_nats_behind(self):
        """[R2] (also Constants in test_set_posterior_reference): a lane 30 nats behind keeps a nonzero float32 weight."""
        logp = LAW.logp_row((Fraction(1, 2), Fraction(1, 2)))
        w = LAW.weights((True, True), (0, -30 * LAW.Q), logp)
        self.assertGreater(w[1], 0.0)
        self.assertTrue(LAW.floor_binds((True, True), (0, -30 * LAW.Q), logp))

    # ------------------------------------------------------------------ simulator battles at the pin [R1]

    def fold_battle(self, name, law=3):
        data = battle(name)
        self.assertEqual(data['source_hash'], self.src.metadata.source_hash)
        key = data['truth']['key']
        views = self.ref(data['owner'], law=law).fold(data['lines'])
        view = views.get(SP.species_key(self.src.universes[key].species)) or views.get(key)
        self.assertIsNotNone(view, f'{name}: the opponent is not in the fold')
        truth = [v.variant_id for v in self.variants(key)].index(data['truth']['variant'])
        return data, key, view, truth

    def items(self, key, view):
        return {normalize_id(self.variants(key)[i].item) for i, s in enumerate(view.support) if s}

    def test_battle_h5_choice_lock(self):
        data, key, law3, truth = self.fold_battle('h5_choice_lock')
        _, _, law2, _ = self.fold_battle('h5_choice_lock', law=2)
        band = [i for i, v in enumerate(self.variants(key)) if normalize_id(v.item) == 'choiceband']
        self.assertFalse(any(law3.hard[i] for i in band))
        self.assertIn('choiceband', dict(law3.facts)['ruled_out_items'])
        self.assertTrue(any(law2.hard[i] for i in band))
        self.assertTrue(law3.support[truth])

    def test_battle_knock_off_names_the_original_and_suppresses_h5(self):
        data, key, law3, truth = self.fold_battle('knockoff_h3b_h5')
        _, _, law2, _ = self.fold_battle('knockoff_h3b_h5', law=2)
        item = normalize_id(data['extra']['item'])
        self.assertEqual(self.items(key, law3), {item})
        self.assertTrue(any(h and normalize_id(self.variants(key)[i].item) != item for i, h in enumerate(law2.hard)))
        self.assertNotIn('choiceband', dict(law3.facts)['ruled_out_items'])   # H5 is frozen once the item is mutated
        self.assertTrue(law3.support[truth])
        self.assertEqual(dict(law3.restarts), {})

    def test_battle_trick_names_the_partner_original_then_a_strike_is_refused(self):
        data, key, law3, truth = self.fold_battle('trick_h3b_then_strike')
        _, _, law2, _ = self.fold_battle('trick_h3b_then_strike', law=2)
        item = normalize_id(data['extra']['item'])
        self.assertEqual(self.items(key, law3), {item})
        self.assertTrue(any(h and normalize_id(self.variants(key)[i].item) != item for i, h in enumerate(law2.hard)))
        trick = next(i for i, line in enumerate(data['lines']) if line.startswith('|-item|p1a') and '[from] move: Trick' in line)
        later = [e for e in strikes(law3) if e['line'] > trick and e['direction'] == 'in']
        self.assertTrue(later)
        self.assertEqual({e['reason'] for e in later}, {'item-changed'})
        self.assertEqual(dict(law3.restarts), {})
        self.assertTrue(law3.support[truth])

    def check_d8(self, name):
        data, key, law3, truth = self.fold_battle(name)
        out = [e for e in strikes(law3) if e['direction'] == 'out']
        self.assertTrue(out, f'{name}: no outgoing strike in the ledger')
        entry = out[0]
        self.assertIn(entry['reason'], ('', 'single-variant'))
        if entry.get('admitted'):
            self.assertGreater(entry['counts'][truth], 0)
        self.assertTrue(law3.support[truth])
        return entry

    def test_battle_d8_ko(self):
        self.check_d8('d8_ko')

    def test_battle_d8_99_percent(self):
        self.check_d8('d8_99')

    def test_battle_d7_fresh_substitute(self):
        data, key, law3, truth = self.fold_battle('d7_fresh_substitute')
        subs = [e for e in strikes(law3) if e.get('observation') == 'substitute']
        self.assertTrue(subs, 'no fresh-Substitute observation in the ledger')
        self.assertIn(subs[0]['reason'], ('', 'single-variant'))
        if subs[0].get('admitted'):
            self.assertGreater(subs[0]['counts'][truth], 0)
        self.assertTrue(law3.support[truth])

    def test_battle_sleep_talk_callee_is_admitted(self):
        data, key, law3, truth = self.fold_battle('sleep_talk_callee')
        line = next(i for i, x in enumerate(data['lines']) if x.startswith('|move|p2a') and 'Sleep Talk' in '|'.join(x.split('|')[5:])
                    and normalize_id(x.split('|')[3]) in data['extra']['hits'])
        entry = next(e for e in strikes(law3) if e['line'] == line)
        self.assertNotEqual(entry['reason'], 'called')
        self.assertIn(entry['reason'], ('', 'single-variant'))
        if entry.get('admitted'):
            self.assertGreater(entry['counts'][truth], 0)
        self.assertTrue(law3.support[truth])

    def test_battle_our_trace_reveals_their_ability(self):
        data, key, law3, truth = self.fold_battle('trace_ours')
        ability = normalize_id(data['extra']['ability'])
        self.assertTrue(any(normalize_id(v.ability) != ability for v in self.variants(key)))
        self.assertEqual({normalize_id(self.variants(key)[i].ability) for i, s in enumerate(law3.support) if s}, {ability})
        self.assertTrue(law3.support[truth])

    def test_battle_their_trace_does_not_narrow_the_copier(self):
        data, key, law3, truth = self.fold_battle('trace_theirs')
        self.assertEqual(law3.mode, 'normal')
        copied = normalize_id(data['extra']['copied'])
        self.assertFalse(any(normalize_id(self.variants(key)[i].ability) == copied for i, s in enumerate(law3.support) if s))
        self.assertTrue(law3.support[truth])

    def test_battle_never_generated_fallback(self):
        """Fallback 3: hard and valid empty with hard nonempty: never-generated, reason 2, conflict, uniform over hard."""
        data, key, law3, truth = self.fold_battle('never_generated')
        self.assertEqual(self.prior[key][truth], 0)
        self.assertEqual(law3.mode, 'never-generated')
        self.assertEqual(law3.reason, LAW.INCONSISTENT)
        self.assertTrue(law3.conflict)
        self.assertEqual(law3.support, law3.hard)
        self.assertEqual(law3.weights, LAW.uniform(law3.support))
        self.assertTrue(law3.support[truth])


if __name__ == '__main__':
    unittest.main()
