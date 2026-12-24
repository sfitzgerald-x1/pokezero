"""Gen 3 batch W09 (WIRE-RULINGS I1; PROVISIONAL): the ported fragment gpu_engine/ported/i1.json and its admission.

The Captain's P6 decision option (ii): W09 admits the five status berries and Persim unconditionally and Leppa Berry
under one pool-level conditional, refused with Transform (finding W09:leppaberry:invalid_with:move:transform). W09 does
not allocate the immutable pp_ups leaf (WIRE-RULINGS M13.R8) a Transform-copied slot's true maxpp needs
(sim/pokemon.ts:1330-1346); the rule is pool level because Trick can hand the berry to a Transform user. W26 allocates
pp_ups and retires W09:leppaberry. Recycle stays unported (its proof is owed by W24).

The admission entry points (gpu_engine/mechanics_guard.py require_ported_pool / require_ported_team) and
ported.unported are exercised on authored pools; no JAX.

Nothing in this file has been run by its author.
"""
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from gpu_engine import ported  # noqa: E402
from gpu_engine import mechanics_guard  # noqa: E402
import test_gpu_engine_ported_refusal as refusal  # noqa: E402

FINDING = 'W09:leppaberry:invalid_with:move:transform'
STATUS_BERRIES = ('cheriberry', 'chestoberry', 'pechaberry', 'rawstberry', 'aspearberry', 'persimberry')
SEVEN = (*STATUS_BERRIES, 'leppaberry')
FAMILY = {'cheriberry': 'I-cureberry', 'chestoberry': 'I-cureberry', 'pechaberry': 'I-cureberry',
          'rawstberry': 'I-cureberry', 'aspearberry': 'I-cureberry', 'persimberry': 'I-persimberry'}
# data/items.ts handler lines (gpu_engine/berries.py:11-17).
SOURCE = {'cheriberry': 'data/items.ts:848', 'chestoberry': 'data/items.ts:889', 'pechaberry': 'data/items.ts:4523',
          'rawstberry': 'data/items.ts:5094', 'aspearberry': 'data/items.ts:292', 'persimberry': 'data/items.ts:4544'}
# The move copiers and callers that W09 leaves unadmitted while its Leppa refusal is active.
# Moves that still stay unported while RL:leppaberry is active (recycle was admitted by W24; mimic/sketch by W26).
COPIERS = ('metronome', 'assist', 'mirrormove')
EXTRA = (*refusal.EXTRA, ('species', 'mew'), *(('moves', m) for m in (*COPIERS, 'recycle', 'transform', 'trick')))


def fragment_doc():
    return ported.loads_fragment((ROOT / 'gpu_engine' / 'ported' / 'i1.json').read_text(encoding='utf-8'))


class FragmentTests(unittest.TestCase):
    def test_the_fragment(self):
        d = fragment_doc()
        self.assertEqual((d['schema'], d['batch']), (ported.SCHEMA, 'W09'))
        self.assertEqual({e['id']: (e['family'], e['source'], e['test']) for e in d['items']},
                         {k: (FAMILY[k], SOURCE[k], 'tests/test_gpu_engine_gen3_w09.py') for k in STATUS_BERRIES})
        self.assertNotIn('leppaberry', {e['id'] for e in d['items']})
        self.assertEqual((d['moves'], d['abilities'], d['retires']), ([], [], []))
        self.assertEqual(d['noop'], {'moves': [], 'abilities': [], 'items': []})
        self.assertEqual(len(d['conditional']), 1)
        rule = d['conditional'][0]
        self.assertEqual({k: rule[k] for k in ('id', 'kind', 'source', 'test', 'invalid_with')},
                         {'id': 'leppaberry', 'kind': 'item', 'source': 'data/items.ts:3372',
                          'test': 'tests/test_gpu_engine_gen3_w09_admission.py',
                          'invalid_with': {'moves': ['transform']}})
        for words in ("P6 decision option (ii)", 'pp_ups', 'M13.R8', 'pool level', 'Trick', 'W26'):
            self.assertIn(words, rule['reason'])

    def test_the_loaded_list_gains_exactly_the_seven(self):
        plist = ported.load()
        without = refusal._list_without('i1.json')
        self.assertIn('W09', plist.batches)
        # leppaberry is already admitted by rage_leppa.json; i1.json adds the six status/confusion berries and W09:leppaberry.
        self.assertEqual(plist.items - without.items, frozenset(STATUS_BERRIES))
        self.assertTrue(frozenset(SEVEN) <= plist.items)
        self.assertEqual((plist.moves, plist.abilities), (without.moves, without.abilities))
        self.assertEqual({(r.batch, r.id) for r in plist.rules} - {(r.batch, r.id) for r in without.rules},
                         {('W09', 'leppaberry')})
        self.assertEqual(set(plist.retired), set(without.retired))


class LeppaTransformPoolRefusalTests(unittest.TestCase):
    """The pool-level refusal through the admission entry points (mechanics_guard) and ported.unported."""

    @classmethod
    def setUpClass(cls):
        cls.plist = ported.load()
        cls.pool = refusal.Pool(cls.plist)
        cls.pool.vocabulary = refusal.vocabulary_for(cls.plist, *EXTRA)
        cls.metadata = {'vocabulary': cls.pool.vocabulary}

    def m(self, team, slot, **kw):
        return self.pool.member(team, slot, **kw)

    def arrays(self, teams):
        """Pool arrays (species / types / moves / item / ability, [N, members, ...]) from teams of ported.Member rows."""
        return dict(species=[[x.species for x in team] for team in teams],
                    types=[[list(x.types) for x in team] for team in teams],
                    moves=[[list(x.moves) for x in team] for team in teams],
                    item=[[x.item for x in team] for team in teams],
                    ability=[[x.ability for x in team] for team in teams])

    def refused(self, teams, context='unit:w09'):
        with self.assertRaises(mechanics_guard.UnportedMechanics) as caught:
            mechanics_guard.require_ported_pool(self.arrays(teams), self.metadata, context=context)
        return caught.exception.findings

    def admitted(self, teams, context='unit:w09'):
        return mechanics_guard.require_ported_pool(self.arrays(teams), self.metadata, context=context)

    def test_a_ditto_with_transform_holding_leppa(self):
        teams = [[self.m(0, 0, species='ditto', moves=('transform',), item='leppaberry')]]
        self.assertEqual(self.refused(teams), (ported.Finding(0, 0, 'item', 'leppaberry', FINDING),))

    def test_leppa_and_transform_on_different_teams_of_one_pool(self):
        teams = [[self.m(0, 0, moves=('tackle',), item='leppaberry')],
                 [self.m(1, 0, species='ditto', moves=('transform',))]]
        self.assertEqual(self.refused(teams), (ported.Finding(0, 0, 'item', 'leppaberry', FINDING),))

    def test_a_mew_with_transform_and_a_leppa_teammate(self):
        team = [self.m(0, 0, species='mew', types=('psychic',), moves=('transform', 'tackle')),
                self.m(0, 1, moves=('tackle',), item='leppaberry')]
        with self.assertRaises(mechanics_guard.UnportedMechanics) as caught:
            mechanics_guard.require_ported_team(team, self.metadata, context='unit:w09:team')
        self.assertEqual(caught.exception.findings, (ported.Finding(0, 1, 'item', 'leppaberry', FINDING),))
        self.assertEqual(ported.unported(team, self.pool.vocabulary, ported=self.plist),
                         (ported.Finding(0, 1, 'item', 'leppaberry', FINDING),))

    def test_leppa_with_trick_and_no_transform_is_admitted(self):
        teams = [[self.m(0, 0, moves=('trick', 'tackle'), item='leppaberry')], [self.m(1, 0, moves=('trick',))]]
        self.assertEqual(self.admitted(teams), self.plist.digest)

    def test_leppa_without_transform_is_admitted(self):
        self.assertEqual(self.admitted([[self.m(0, 0, item='leppaberry')]]), self.plist.digest)

    def test_the_six_status_berries_with_transform_are_admitted(self):
        team = [self.m(0, i, item=name, moves=('transform',) if i == 0 else ('tackle',))
                for i, name in enumerate(STATUS_BERRIES)]
        self.assertEqual(self.admitted([team]), self.plist.digest)

    def test_a_retirement_of_w09_leppaberry_admits_the_ditto(self):
        """The W26 shape: a later fragment retiring W09:leppaberry (here a test-only copy of the list) admits case (a)."""
        retiring = {'schema': ported.SCHEMA, 'batch': 'W26TEST', 'retires': ['W09:leppaberry']}
        retired = ported.build([*refusal._fragments(), ('zz_w26_test.json', retiring)])
        self.assertIn(('W09', 'leppaberry'), retired.retired)
        self.assertIn('leppaberry', retired.items)
        teams = [[self.m(0, 0, species='ditto', moves=('transform',), item='leppaberry')]]
        with mock.patch.object(ported, 'load', return_value=retired):
            self.assertEqual(self.admitted(teams), retired.digest)
        self.assertEqual(ported.unported(teams[0], self.pool.vocabulary, ported=retired), ())

    def test_copiers_and_callers_stay_unadmitted_while_the_refusal_is_active(self):
        self.assertIn(('W09', 'leppaberry'), {(r.batch, r.id) for r in self.plist.rules})
        for move in COPIERS:
            with self.subTest(move=move):
                self.assertNotIn(move, self.plist.moves)
                findings = self.refused([[self.m(0, 0, moves=(move,), item='leppaberry')]])
                self.assertIn(ported.Finding(0, 0, 'move', move, 'unported'), findings)

    def test_recycle_is_refused_with_leppa(self):
        """Rule 8: W24 admits Recycle (gpu_engine/ported/m10.json) and W26 admits Mimic and Sketch
        (gpu_engine/ported/m13.json), while rage_leppa.json's RL:leppaberry conditional still refuses Leppa beside each
        of them until RL's rule is retired."""
        for move in ('recycle', 'mimic', 'sketch'):
            with self.subTest(move=move):
                self.assertIn(move, self.plist.moves)
                findings = self.refused([[self.m(0, 0, moves=(move, 'tackle'), item='leppaberry')]])
                self.assertIn(ported.Finding(0, 0, 'item', 'leppaberry', f'RL:leppaberry:invalid_with:move:{move}'),
                              findings)

    def test_the_real_vocabulary_names_every_operand(self):
        if not refusal.FULL_VOCABULARY_FIXTURE.exists():
            self.skipTest('pool metadata fixture is absent')
        vocabulary = json.loads(refusal.FULL_VOCABULARY_FIXTURE.read_text(encoding='utf-8'))['vocabulary']
        if len(vocabulary.get('moves', ())) < 300:
            self.skipTest('fixture vocabulary is not the full Gen 3 vocabulary')
        for name in SEVEN:
            self.assertIn(name, vocabulary['items'])
        self.assertIn('transform', vocabulary['moves'])


if __name__ == '__main__':
    unittest.main()
