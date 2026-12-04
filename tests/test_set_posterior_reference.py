"""The scalar Bayesian reference of the shared set-posterior law (laws 2 and 3): gate R's fixtures.

Pure Python: the pinned Showdown dex and gen3 randbats source, no engine, JAX or Showdown process. Fixtures are the real
screen r5a roots in tests/fixtures/set_posterior (see test_depthn_set_posterior), plus line edits for the law-3 rules r5a
roots do not exercise (off-model, evidence restart, H5 choice lock, H3b Knock Off, H6 ability exclusions).
"""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import unittest

from _showdown_root import requires_showdown, showdown_root_str
from pokezero import set_posterior as SP
from pokezero import set_posterior_law as LAW
from pokezero import set_posterior_reference as R
from pokezero.dex import load_showdown_dex_cached, normalize_id
from pokezero.generator_weights import load_generator_weights
from pokezero.randbat import load_gen3_randbat_source_cached

FIXTURES = Path(__file__).parent / 'fixtures' / 'set_posterior'
NAMES = sorted(p.stem for p in FIXTURES.glob('*.json'))
SUPPORT_DEPENDENT = {'single-variant', 'single-variant-off-model', 'no-support', 'core-unsupported', 'ambiguous-band',
                     'effectiveness-disagreement'}


def fixture(name):
    data = json.loads((FIXTURES / (name + '.json')).read_text())
    if hashlib.sha256(''.join(x + '\n' for x in data['request']['lines']).encode()).hexdigest() != data['prefix_sha256']:
        raise ValueError('fixture prefix changed')
    return data


def bits(mask):
    return [i for i in range(64) if mask >> i & 1]


class Constants(unittest.TestCase):
    def test_log_q_literal_is_its_definition(self):
        self.assertEqual(LAW.log_q_table(), LAW.LOG_Q)
        self.assertEqual(LAW.LOG_Q[16], 0)
        self.assertTrue(all(LAW.LOG_Q[c] < LAW.LOG_Q[c + 1] for c in range(1, 16)))

    def test_weights_routine(self):
        prior = (Fraction(1, 2), Fraction(1, 4), Fraction(1, 4), Fraction(0))
        logp = LAW.logp_row(prior)
        self.assertEqual(logp[0], 0)
        self.assertIsNone(logp[3])
        w = LAW.weights((True, True, True, False), (0, 0, 0, 0), logp)
        for a, b in zip(w, (0.5, 0.25, 0.25, 0.0)):
            self.assertAlmostEqual(a, b, delta=1e-5)
        # a strike fitting 16, 8 and 4 rolls multiplies by 1, 1/2 and 1/4
        w = LAW.weights((True, True, True, False), (LAW.LOG_Q[16], LAW.LOG_Q[8], LAW.LOG_Q[4], 0), logp)
        exact = LAW.exact((True, True, True, False), prior, (Fraction(1), Fraction(1, 2), Fraction(1, 4), Fraction(0)))
        for a, b in zip(w, exact):
            self.assertAlmostEqual(a, float(b), delta=1e-5)
        self.assertEqual(sum(exact), 1)

    def test_floor_keeps_every_support_lane_nonzero(self):
        prior = (Fraction(1, 2), Fraction(1, 2))
        logp = LAW.logp_row(prior)
        behind = 30 * LAW.Q   # 30 nats behind the leader: exp(-30) would underflow nothing in float32, but the floor binds
        w = LAW.weights((True, True), (0, -behind), logp)
        self.assertGreater(w[1], 0.0)
        self.assertAlmostEqual(w[1] / w[0], LAW.f32(__import__('math').exp(-20.0)), delta=1e-12)
        self.assertTrue(LAW.floor_binds((True, True), (0, -behind), logp))
        self.assertFalse(LAW.floor_binds((True, True), (0, -LAW.FLOOR // 2), logp))
        for lanes in ((0, -LAW.FLOOR * 3), (-100 * LAW.Q, 0)):
            w = LAW.weights((True, True, False), lanes + (0,), logp + (None,))
            self.assertEqual([x > 0 for x in w], [True, True, False])

    def test_law_hash_binds_prior_and_law(self):
        a = LAW.law_sha256(law=3, prior_sha256='x', source_binding='s')
        self.assertNotEqual(a, LAW.law_sha256(law=2, prior_sha256='x', source_binding='s'))
        self.assertNotEqual(a, LAW.law_sha256(law=3, prior_sha256='y', source_binding='s'))


@requires_showdown('the reference needs the pinned gen3 randbats source and dex')
class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dex = load_showdown_dex_cached(showdown_root_str())
        cls.src = load_gen3_randbat_source_cached(showdown_root_str())
        cls.table = load_generator_weights(cls.src)
        cls.prior = R.p1_context_average(cls.src, cls.table)

    def ref(self, data, law=3, **kwargs):
        self.assertEqual(data['source_hash'], self.src.metadata.source_hash)
        return R.Reference(source=self.src, dex=self.dex, prior=self.prior, owner=data['owner'], law=law,
                           format_id=data['format_id'], **kwargs)

    def variants(self, key):
        return self.src.universe_for(key).variants


class Fixtures(Base):
    def test_every_fixture_agrees_with_set_posterior_on_the_event_time_support(self):
        report = {}
        for name in NAMES:
            with self.subTest(fixture=name):
                data = fixture(name)
                views = self.ref(data).fold(data['request']['lines'])
                for key, expected in data['posterior'].items():
                    view = views.get(key)
                    self.assertIsNotNone(view, f'{name}: {key} missing from the reference')
                    ours = {e['line']: e for e in view.ledger if e.get('kind') == 'strike'}
                    for strike in expected['strikes']:
                        mine = ours.get(strike['line'])
                        self.assertIsNotNone(mine, f'{name}: strike at line {strike["line"]} missing')
                        if not strike['admitted']:
                            if strike['reason'] in SUPPORT_DEPENDENT or strike['reason'] == LAW.OFF_MODEL:
                                report[(name, key, strike['line'])] = ('fixture refused', strike['reason'], mine['reason'])
                                continue
                            self.assertEqual(mine['reason'], strike['reason'], f'{name}: {key}@{strike["line"]}')
                            continue
                        if mine['reason']:
                            # The reference's own refusals beyond set_posterior: support-dependent verdicts, the off-model
                            # drop and R6's engine-gap guard.
                            self.assertIn(mine['reason'], SUPPORT_DEPENDENT | {LAW.OFF_MODEL, 'engine-unmodeled'},
                                          f'{name}: {key}@{strike["line"]}')
                            report[(name, key, strike['line'])] = ('reference refused', mine['reason'])
                            continue
                        for v in set(bits(mine['support'])) & set(expected['hard']):
                            self.assertEqual(mine['counts'][v], strike['counts'][v], f'{name}: {key}@{strike["line"]} lane {v}')
                    if view.mode == 'normal':
                        self.assertLessEqual({i for i, s in enumerate(view.support) if s}, set(expected['hard']),
                                             f'{name}: {key} support outside the root hard support')
                    self.assertAlmostEqual(sum(view.weights), 1.0, delta=1e-6)   # float32 lanes
                    self.assertEqual(sum(view.exact), 1)
                    for w, x in zip(view.weights, view.exact):
                        self.assertAlmostEqual(w, float(x), delta=1e-4)
        print('support-dependent differences (event time vs root time):', json.dumps({'/'.join(map(str, k)): v for k, v in report.items()}))

    def test_cb_collapse_pins_the_choice_band_variant(self):
        data = fixture('cb_collapse')
        view = self.ref(data).fold(data['request']['lines'])['rhydon']
        self.assertEqual([i for i, s in enumerate(view.support) if s], [3])
        self.assertEqual(normalize_id(self.variants('rhydon')[3].item), 'choiceband')
        self.assertEqual(view.weights[3], 1.0)
        self.assertFalse(view.conflict)

    def test_law2_is_the_prior_on_todays_hard_support(self):
        for name in ('cb_collapse', 'cb_excluded', 'hp_effectiveness'):
            with self.subTest(fixture=name):
                data = fixture(name)
                views = self.ref(data, law=2).fold(data['request']['lines'])
                for key, expected in data['posterior'].items():
                    view = views[key]
                    prior = self.prior[key]
                    hard = set(expected['hard'])
                    want = [i in hard and prior[i] > 0 for i in range(len(prior))]
                    self.assertEqual(list(view.support), want)
                    total = sum(p for i, p in enumerate(prior) if want[i])
                    for i, w in enumerate(view.weights):
                        self.assertAlmostEqual(w, float(prior[i] / total) if want[i] else 0.0, delta=1e-5)
                    self.assertTrue(all(l == 0 for l in view.loglik))
                    self.assertFalse(any(e.get('kind') == 'strike' for e in view.ledger))

    def test_incremental_decision_states_equal_prefix_refolds(self):
        for name in ('pursuit_switch', 'refusal_item_changed', 'refusal_ambiguous_flail', 'refusal_endure'):
            with self.subTest(fixture=name):
                data = fixture(name)
                lines = data['request']['lines']
                for law in (2, 3):
                    ref = self.ref(data, law=law)
                    points = ref.decision_points(lines)
                    self.assertTrue(points)
                    self.assertEqual(points[-1][0], len(lines) - 1)
                    for line, state in points:
                        fresh = self.ref(data, law=law).fold(lines[:line + 1])
                        self.assertEqual({k: v.to_payload() for k, v in state.items()},
                                         {k: v.to_payload() for k, v in fresh.items()}, f'{name} law {law} at line {line}')


class Edits(Base):
    def lines_with(self, data, extra, before_last=True):
        lines = list(data['request']['lines'])
        at = len(lines) - 1 if before_last else len(lines)
        return lines[:at] + list(extra) + lines[at:]

    def idents(self, data, key):
        """(foe ident, foe species name as the lines show it, our active ident) at the end of the prefix."""
        foe = 'p2' if data['owner'] == 'p1' else 'p1'
        foe_ident = me_ident = name = None
        for line in data['request']['lines']:
            p = line.split('|')
            if len(p) > 3 and p[1] in ('switch', 'drag', 'replace'):
                if p[2].startswith(foe) and SP.species_key(p[3].split(',')[0]) == key:
                    foe_ident, name = p[2], p[3].split(',')[0]
                elif p[2].startswith(data['owner']):
                    me_ident = p[2]
        return foe_ident, name, me_ident

    def test_off_model_strike_is_dropped_and_sets_conflict(self):
        data = fixture('cb_excluded')
        lines = list(data['request']['lines'])
        at = next(s['line'] for s in data['census']['strikes'] if s['reason'] is None)
        _, _, me = self.idents(data, 'snorlax')
        damage = next(i for i in range(at + 1, len(lines)) if lines[i].startswith('|-damage|' + me))
        parts = lines[damage].split('|')
        hp, rest = parts[3].split('/', 1)
        before = next(s['hp_before'] for s in SP.parse_strikes(lines, data['owner']) if s['line'] == at)
        parts[3] = f'{before - 1}/{rest}'   # a 1 HP hit: no Snorlax variant's Body Slam fits
        lines[damage] = '|'.join(parts)
        view = self.ref(data).fold(lines)['snorlax']
        entry = next(e for e in view.ledger if e.get('line') == at)
        self.assertEqual(entry['reason'], LAW.OFF_MODEL)
        self.assertTrue(view.conflict)
        self.assertEqual(view.mode, 'normal')
        self.assertTrue(all(l == 0 for l in view.loglik))

    def test_a_later_reveal_contradicting_damage_restarts_the_evidence(self):
        data = fixture('cb_collapse')
        variants = self.variants('rhydon')
        only_others = sorted({normalize_id(m) for v in variants[:3] for m in v.moves}
                             - {normalize_id(m) for m in variants[3].moves})
        only_others = [m for m in only_others if not m.startswith('hiddenpower')]
        foe, name, me = self.idents(data, 'rhydon')
        lines = self.lines_with(data, [f'|move|{foe}|{only_others[0]}|{me}'])
        view = self.ref(data).fold(lines)['rhydon']
        self.assertEqual(dict(view.restarts), {'contradiction': 1})
        self.assertEqual(view.mode, 'normal')
        self.assertTrue(view.conflict)
        self.assertFalse(view.support[3])
        self.assertTrue(any(view.support))
        self.assertTrue(all(l == 0 for l in view.loglik))

    def test_h5_broken_choice_lock_removes_choice_band(self):
        data = fixture('cb_excluded')
        variants = self.variants('snorlax')
        foe, name, me = self.idents(data, 'snorlax')
        cb = [i for i, v in enumerate(variants) if normalize_id(v.item) == 'choiceband']
        self.assertTrue(cb)
        moves = lambda i: {normalize_id(x) for x in variants[i].moves}
        candidates = sorted(m for i in cb if 'bodyslam' in moves(i) for m in moves(i)
                            if m != 'bodyslam' and not m.startswith('hiddenpower'))
        self.assertTrue(candidates, 'a Choice Band Snorlax variant with Body Slam and another move')
        move = candidates[0]
        lines = self.lines_with(data, [f'|move|{foe}|{move}|{me}'])
        law3 = self.ref(data).fold(lines)['snorlax']
        law2 = self.ref(data, law=2).fold(lines)['snorlax']
        self.assertFalse(any(law3.hard[i] for i in cb))
        self.assertTrue(any(law2.hard[i] for i in cb if move in moves(i)))
        self.assertLessEqual({i for i, h in enumerate(law3.hard) if h}, {i for i, h in enumerate(law2.hard) if h})

    def test_h3b_knock_off_names_the_original_item(self):
        data = fixture('cb_excluded')
        foe, name, me = self.idents(data, 'snorlax')
        lines = self.lines_with(data, [f'|-enditem|{foe}|Leftovers|[from] move: Knock Off|[of] {me}'])
        law3 = self.ref(data).fold(lines)['snorlax']
        law2 = self.ref(data, law=2).fold(lines)['snorlax']
        variants = self.variants('snorlax')
        self.assertTrue(all(normalize_id(variants[i].item) == 'leftovers' for i, h in enumerate(law3.hard) if h))
        self.assertTrue(any(h and normalize_id(variants[i].item) != 'leftovers' for i, h in enumerate(law2.hard)))

    def test_h6_scan_only_two_ability_species_and_built_rules(self):
        every = {name for name, _, _ in LAW.H6_CANDIDATES}
        h6 = R._H6('p1', 'p2', {'side': {'pokemon': [{'moves': ['surf', 'hiddenpowerwater', 'growl']}]}}, self.dex, built=every)
        counter = R._H6('p1', 'p2', {'side': {'pokemon': [{'moves': ['surf', 'hiddenpowerwater', 'growl']}]}}, self.dex)
        for line in ('|switch|p2a: Kabutops|Kabutops, L84, M|100/100', '|switch|p1a: Starmie|Starmie, L80|250/250',
                     '|turn|1', '|move|p1a: Starmie|Surf|p2a: Kabutops', '|-crit|p2a: Kabutops', '|-damage|p2a: Kabutops|40/100',
                     '|move|p2a: Kabutops|Double-Edge|p1a: Starmie', '|-damage|p1a: Starmie|100/250',
                     '|-damage|p2a: Kabutops|30/100|[from] Recoil', '|turn|2',
                     '|switch|p2a: Mantine|Mantine, L80, M|100/100', '|move|p1a: Starmie|Hidden Power|p2a: Mantine',
                     '|-damage|p2a: Mantine|80/100', '|-status|p2a: Mantine|slp', '|turn|3',
                     '|switch|p2a: Aerodactyl|Aerodactyl, L80, M|100/100', '|move|p2a: Aerodactyl|Double-Edge|p1a: Starmie',
                     '|-damage|p1a: Starmie|50/250', '|-damage|p2a: Aerodactyl|90/100|[from] Recoil', '|turn|4',
                     '|switch|p2a: Tentacruel|Tentacruel, L80, M|100/100', '|move|p2a: Tentacruel|Swords Dance|p2a: Tentacruel',
                     '|-boost|p2a: Tentacruel|atk|2', '|move|p1a: Starmie|Growl|p2a: Tentacruel', '|-unboost|p2a: Tentacruel|atk|1',
                     '|turn|5', '|switch|p2a: Snorlax|Snorlax, L80, M|100/100', '|-status|p2a: Snorlax|tox',
                     '|switch|p2a: Ariados|Ariados, L80, M|100/100', '|-status|p2a: Ariados|slp|[from] move: Rest'):
            h6.line(line)
            counter.line(line)
        self.assertEqual(h6.excluded, {'kabutops': {'battlearmor', 'shellarmor'}, 'mantine': {'waterabsorb'},
                                       'aerodactyl': {'rockhead'}, 'tentacruel': {'clearbody'}, 'snorlax': {'immunity'},
                                       'ariados': {'insomnia'}})
        self.assertEqual(set(h6.fired), {'H6a-crit', 'H6e-water-hit', 'H6d-recoil', 'H6f-foe-unboost', 'H6b-poison', 'H6c-sleep'})
        # This law version builds no H6 sub-rule (all deferred under R7): the default scan counts, and excludes nothing.
        self.assertEqual(LAW.H6_RULES, ())
        self.assertEqual(counter.fired, h6.fired)
        self.assertEqual(counter.excluded, {})

    def test_h6_self_inflicted_and_struggle_do_not_exclude(self):
        h6 = R._H6('p1', 'p2', {'side': {'pokemon': [{'moves': ['tackle']}]}}, self.dex)
        for line in ('|switch|p2a: Tentacruel|Tentacruel, L80, M|100/100', '|move|p2a: Tentacruel|Superpower|p1a: X',
                     '|-unboost|p2a: Tentacruel|atk|1', '|switch|p2a: Aerodactyl|Aerodactyl, L80, M|100/100',
                     '|move|p2a: Aerodactyl|Struggle|p1a: X', '|-damage|p2a: Aerodactyl|90/100|[from] Recoil'):
            h6.line(line)
        self.assertEqual(h6.excluded, {})

    def test_h6_poison_is_deferred_and_keeps_immunity_under_law3(self):
        data = fixture('cb_excluded')
        foe, name, me = self.idents(data, 'snorlax')
        variants = self.variants('snorlax')
        immunity = [i for i, v in enumerate(variants) if normalize_id(v.ability) == 'immunity']
        self.assertTrue(immunity)
        before = self.ref(data).fold(self.lines_with(data, []))['snorlax']
        after = self.ref(data).fold(self.lines_with(data, [f'|-status|{foe}|tox']))['snorlax']
        self.assertTrue(any(before.hard[i] for i in immunity))
        self.assertEqual(after.hard, before.hard)

    def test_absorb_heal_to_full_keeps_leftovers_on_the_host(self):
        """The host law's side of the absorb-heal non-proc fix: an action-phase Water / Volt Absorb heal back to full
        replaces the pre-item snapshot, so the upkeep with no Leftovers line rules nothing out (the device matches this
        under the law; gpu_engine/effect_probes/absorb_leftovers_*)."""
        for species, ability, move in (('Poliwrath', 'Water Absorb', 'Surf'), ('Lanturn', 'Volt Absorb', 'Thunderbolt'),
                                       ('Vaporeon', 'Water Absorb', 'Surf'), ('Jolteon', 'Volt Absorb', 'Thunderbolt')):
            with self.subTest(species=species):
                # The HP drop comes from Spikes on entry (an action-phase line that reveals no move of the mon), then the
                # absorbed hit heals back to full before the upkeep.
                lines = ['|start', '|switch|p1a: Slowbro|Slowbro, L100, M|300/300', '|switch|p2a: Blissey|Blissey, L80, F|100/100',
                         '|turn|1', '|move|p1a: Slowbro|Spikes|p2a: Blissey', '|-sidestart|p2: Player|Spikes', '|', '|upkeep',
                         '|turn|2', f'|switch|p2a: {species}|{species}, L80, M|100/100', f'|-damage|p2a: {species}|88/100|[from] Spikes',
                         f'|move|p1a: Slowbro|{move}|p2a: {species}',
                         f'|-heal|p2a: {species}|100/100|[from] ability: {ability}|[of] p1a: Slowbro', '|', '|upkeep', '|turn|3']
                key = SP.species_key(species)
                variants = self.variants(key)
                for law in (2, 3):
                    view = R.Reference(source=self.src, dex=self.dex, prior=self.prior, owner='p1', law=law).fold(lines)[key]
                    leftovers = [i for i, v in enumerate(variants) if normalize_id(v.item) == 'leftovers']
                    self.assertTrue(any(view.hard[i] for i in leftovers), f'{species} law {law}: Leftovers ruled out')
                    self.assertEqual(view.mode, 'normal')

    def test_growth_of_hard_restarts_evidence_without_conflict(self):
        from pokezero.belief import RevealedPokemonBelief
        ref = R.Reference(source=self.src, dex=self.dex, prior=self.prior, owner='p1')
        variants = self.variants('snorlax')
        valid = [i for i, p in enumerate(self.prior['snorlax']) if p > 0]
        move = next(m for i in valid for m in (normalize_id(x) for x in variants[i].moves)
                    if not m.startswith('hiddenpower') and not all(m in {normalize_id(x) for x in variants[j].moves} for j in valid))
        narrow = RevealedPokemonBelief(showdown_slot='p2', species='Snorlax', revealed_moves=(move,))
        wide = RevealedPokemonBelief(showdown_slot='p2', species='Snorlax')
        mons = {}
        ref._update_hard(mons, (narrow,), None, 1)
        mon = mons['snorlax']
        mon.loglik = [-5 * LAW.Q if h else 0 for h in mon.hard]
        ref._update_hard(mons, (wide,), None, 2)
        self.assertEqual(mon.restarts, {'growth': 1})
        self.assertFalse(mon.conflict)
        self.assertTrue(all(l == 0 for l in mon.loglik))
        self.assertTrue(all(mon.evid))


if __name__ == '__main__':
    unittest.main()
