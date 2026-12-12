import json
from pathlib import Path
import unittest

from pokezero.gen3_universe import (
    GEN3_UNIVERSE_COUNTS,
    Gen3UniverseError,
    gen3_universe_from_payload,
    load_gen3_universe,
)
from _showdown_root import requires_showdown, showdown_root


def _payload():
    move = lambda key, num, name=None, nonstandard=None: dict(key=key, name=name or key, num=num, gen=3 if num <= 354 else 4,
                                                             nonstandard=nonstandard)
    return dict(
        moves=[move('tackle', 33), move('hiddenpower', 237), move('hiddenpowerfire', 237), move('psybeam', 60),
               move('shadowstrike', 9001, nonstandard='CAP'), move('aquajet', 453)],
        abilities=[dict(id='noability', name='No Ability', num=0, gen=0, exists=True, nonstandard='Past'),
                   dict(id='damp', name='Damp', num=6, gen=3, exists=True, nonstandard=None),
                   dict(id='adaptability', name='Adaptability', num=91, gen=4, exists=True, nonstandard=None)],
        items=[dict(id='leftovers', name='Leftovers', num=234, gen=2, exists=True, nonstandard=None, handlers=['onResidual']),
               dict(id='mail', name='Mail', num=137, gen=2, exists=True, nonstandard=None, handlers=['onTakeItem']),
               dict(id='pokeball', name='Poke Ball', num=4, gen=1, exists=True, nonstandard=None, handlers=[]),
               dict(id='berserkgene', name='Berserk Gene', num=0, gen=2, exists=True, nonstandard='Past',
                    handlers=['onUpdate'])],
        species=[dict(id='castform', name='Castform', num=351, gen=3, exists=True, nonstandard=None, battleOnly=None),
                 dict(id='castformsunny', name='Castform-Sunny', num=351, gen=3, exists=True, nonstandard=None,
                      battleOnly='Castform'),
                 dict(id='missingno', name='MissingNo.', num=0, gen=1, exists=True, nonstandard='Custom', battleOnly=None),
                 dict(id='lucario', name='Lucario', num=448, gen=4, exists=True, nonstandard=None, battleOnly=None)])


class Gen3UniverseFilterTests(unittest.TestCase):
    """The filtering rules on a synthetic payload; runs without a Showdown checkout."""

    def test_filters(self):
        u = gen3_universe_from_payload(_payload(), check_counts=False)
        self.assertEqual(u.moves, ('hiddenpower', 'psybeam', 'tackle'))
        self.assertEqual(u.hidden_power_types, ('hiddenpowerfire',))
        self.assertEqual(u.abilities, ('damp',))
        self.assertEqual(u.items, ('leftovers', 'mail', 'pokeball'))
        self.assertEqual(u.battle_items, ('leftovers',))
        self.assertEqual(u.species, ('castform', 'castformsunny'))
        self.assertEqual(u.team_species, ('castform',))
        self.assertEqual(u.names['castformsunny'], 'Castform-Sunny')

    def test_counts_are_enforced(self):
        with self.assertRaises(Gen3UniverseError):
            gen3_universe_from_payload(_payload())


@requires_showdown()
class Gen3UniverseDexTests(unittest.TestCase):
    """Against the real Gen 3 dex of the pinned checkout."""

    @classmethod
    def setUpClass(cls):
        cls.root = showdown_root()
        if not (cls.root / 'dist' / 'sim' / 'index.js').exists():
            raise unittest.SkipTest(f'needs a built Showdown checkout (dist/ missing under {cls.root})')
        cls.u = load_gen3_universe(cls.root)

    def test_closed_counts(self):
        self.assertEqual(self.u.counts(), dict(GEN3_UNIVERSE_COUNTS))

    def test_sorted_unique(self):
        for name in GEN3_UNIVERSE_COUNTS:
            values = getattr(self.u, name)
            self.assertEqual(list(values), sorted(set(values)), name)

    def test_known_members(self):
        for move in ('struggle', 'hiddenpower', 'psybeam', 'metronome', 'sketch', 'doomdesire', 'psychoboost'):
            self.assertIn(move, self.u.moves)
        self.assertNotIn('hiddenpowerwater', self.u.moves)
        self.assertIn('hiddenpowerwater', self.u.hidden_power_types)
        for ability in ('damp', 'illuminate', 'lightningrod', 'raindish', 'stench', 'airlock'):
            self.assertIn(ability, self.u.abilities)
        for item in ('chestoberry', 'leftovers', 'quickclaw', 'seaincense', 'deepseatooth', 'lumberry'):
            self.assertIn(item, self.u.battle_items)
        self.assertIn('mail', self.u.items)
        self.assertNotIn('mail', self.u.battle_items)
        self.assertNotIn('pokeball', self.u.battle_items)
        self.assertNotIn('razzberry', self.u.battle_items)   # Pokeblock-only berry: no battle effect
        for species in ('deoxysattack', 'unown', 'castform', 'jirachi', 'bulbasaur'):
            self.assertIn(species, self.u.team_species)
        self.assertIn('castformsunny', self.u.species)
        self.assertNotIn('castformsunny', self.u.team_species)
        self.assertNotIn('missingno', self.u.species)
        self.assertEqual(self.u.names['hiddenpowerwater'], 'Hidden Power Water')
        self.assertEqual(self.u.names['mrmime'], 'Mr. Mime')

    def test_random_battle_generator_is_inside_the_universe(self):
        from pokezero.randbat_vocab import GEN3_RANDBAT_ITEMS
        from pokezero.dex import normalize_id
        sets = json.loads((self.root / 'data' / 'random-battles' / 'gen3' / 'sets.json').read_text())
        moves = set(self.u.moves) | set(self.u.hidden_power_types)
        for species, entry in sets.items():
            self.assertIn(species, self.u.team_species)
            for s in entry['sets']:
                for move in s['movepool']:
                    self.assertIn(move, moves)
                for ability in s.get('abilities', []):
                    self.assertIn(normalize_id(ability), self.u.abilities)
        for item in GEN3_RANDBAT_ITEMS:
            self.assertIn(normalize_id(item), self.u.battle_items)


if __name__ == '__main__':
    unittest.main()
