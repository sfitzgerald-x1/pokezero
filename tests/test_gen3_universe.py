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
                    handlers=['onUpdate']),
               dict(id='quickclaw', name='Quick Claw', num=217, gen=2, exists=True, nonstandard=None, handlers=[]),
               dict(id='razzberry', name='Razz Berry', num=168, gen=3, exists=True, nonstandard=None, handlers=[])],
        gen3_scripts="if (this.battle.quickClawRoll && this.hasItem('quickclaw')) {",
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
        self.assertEqual(u.items, ('leftovers', 'mail', 'pokeball', 'quickclaw', 'razzberry'))
        self.assertEqual(u.battle_items, ('leftovers', 'mail', 'quickclaw'))
        self.assertEqual(u.species, ('castform', 'castformsunny'))
        self.assertEqual(u.team_species, ('castform',))
        self.assertEqual(u.names['castformsunny'], 'Castform-Sunny')

    def test_counts_are_enforced(self):
        with self.assertRaises(Gen3UniverseError):
            gen3_universe_from_payload(_payload())

    def test_script_effect_item_must_still_be_in_the_scripts(self):
        payload = _payload()
        payload['gen3_scripts'] = ''
        with self.assertRaises(Gen3UniverseError):
            gen3_universe_from_payload(payload, check_counts=False)


# Independent expected list (written out by hand, not computed by the module): the 61 Gen 3 held items with an in-battle
# effect = 106 standard held items - 20 berries that only make Pokeblocks - 12 Poke Balls - 6 evolution stones
# - Dragon Scale, Up-Grade - 5 fossils.
EXPECTED_BATTLE_ITEMS = frozenset('''
aguavberry apicotberry aspearberry blackbelt blackglasses brightpowder charcoal cheriberry chestoberry choiceband
deepseascale deepseatooth dragonfang figyberry focusband ganlonberry hardstone iapapaberry kingsrock lansatberry
laxincense leftovers leppaberry liechiberry lightball luckypunch lumberry machobrace magnet magoberry mail mentalherb
metalcoat metalpowder miracleseed mysticwater nevermeltice oranberry pechaberry persimberry petayaberry poisonbarb
quickclaw rawstberry salacberry scopelens seaincense sharpbeak shellbell silkscarf silverpowder sitrusberry softsand
souldew spelltag starfberry stick thickclub twistedspoon whiteherb wikiberry
'''.split())
EXPECTED_INERT_ITEMS = frozenset('''
belueberry blukberry cornnberry durinberry grepaberry hondewberry kelpsyberry magostberry nanabberry nomelberry
pamtreberry pinapberry pomegberry qualotberry rabutaberry razzberry spelonberry tamatoberry watmelberry wepearberry
diveball friendball greatball luxuryball masterball nestball netball pokeball premierball repeatball timerball ultraball
firestone leafstone moonstone sunstone thunderstone waterstone dragonscale upgrade
clawfossil domefossil helixfossil rootfossil oldamber
'''.split())

# Trick in a pinned Gen 3 battle: it must fail against Mail and succeed against Leftovers (Mail's onTakeItem is a real
# battle effect, which is why Mail is a battle item).
_TRICK_SCRIPT = r'''
const root = process.argv[1], target = process.argv[2];
const {Battle} = require(root + '/dist/sim/battle');
const {Teams} = require(root + '/dist/sim/teams');
const mon = (species, item, move) => ({name: species, species, item, ability: '', moves: [move], nature: 'Hardy',
  evs: {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0}, ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31},
  level: 100, gender: ''});
const battle = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
battle.setPlayer('p1', {name: 'a', team: Teams.pack([mon('Alakazam', 'Choice Band', 'trick')])});
battle.setPlayer('p2', {name: 'b', team: Teams.pack([mon('Snorlax', target, 'splash')])});
battle.makeChoices('move 1', 'move 1');
console.log(JSON.stringify({p1: battle.p1.active[0].item, p2: battle.p2.active[0].item}));
'''


# Quick Claw in pinned Gen 3 battles: a slow holder (Snorlax) sometimes moves before a fast foe (Jolteon), which never
# happens with Leftovers. This is the script-implemented effect that makes Quick Claw a battle item.
_QUICK_CLAW_SCRIPT = r'''
const root = process.argv[1];
const {Battle} = require(root + '/dist/sim/battle');
const {Teams} = require(root + '/dist/sim/teams');
const mon = (species, item) => ({name: species, species, item, ability: '', moves: ['splash'], nature: 'Hardy',
  evs: {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0}, ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31},
  level: 100, gender: ''});
const out = {};
for (const item of ['Quick Claw', 'Leftovers']) {
  let first = 0;
  for (let s = 1; s <= 200; s++) {
    const battle = new Battle({formatid: 'gen3customgame', seed: [s, 2, 3, 4]});
    battle.setPlayer('p1', {name: 'a', team: Teams.pack([mon('Snorlax', item)])});
    battle.setPlayer('p2', {name: 'b', team: Teams.pack([mon('Jolteon', 'Leftovers')])});
    battle.makeChoices('move 1', 'move 1');
    if (battle.log.filter(line => line.startsWith('|move|'))[0].startsWith('|move|p1a')) first++;
  }
  out[item] = first;
}
console.log(JSON.stringify(out));
'''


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
        self.assertEqual(len(self.u.battle_items), 61)

    def test_battle_items_equal_the_independent_list(self):
        self.assertEqual(set(self.u.battle_items), EXPECTED_BATTLE_ITEMS)
        self.assertEqual(set(self.u.items) - set(self.u.battle_items), EXPECTED_INERT_ITEMS)
        self.assertEqual(len(EXPECTED_BATTLE_ITEMS) + len(EXPECTED_INERT_ITEMS), 106)

    def test_quick_claw_changes_turn_order_in_pinned_battles(self):
        from pokezero.node_json import run_node_json
        counts = run_node_json(_QUICK_CLAW_SCRIPT, str(self.root), what='Quick Claw turn order')
        self.assertEqual(counts['Leftovers'], 0)
        self.assertGreaterEqual(counts['Quick Claw'], 20)   # a 20% roll over 200 seeded battles (41 at the pin)
        self.assertLessEqual(counts['Quick Claw'], 70)

    def test_mail_blocks_trick_in_a_pinned_battle(self):
        import json
        from pokezero.node_json import run_node_json
        mail = run_node_json(_TRICK_SCRIPT, str(self.root), 'Mail', what='Trick against Mail')
        leftovers = run_node_json(_TRICK_SCRIPT, str(self.root), 'Leftovers', what='Trick against Leftovers')
        self.assertEqual(mail, {'p1': 'choiceband', 'p2': 'mail'})
        self.assertEqual(leftovers, {'p1': 'leftovers', 'p2': 'choiceband'})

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
        self.assertIn('mail', self.u.battle_items)
        self.assertIn('quickclaw', self.u.battle_items)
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
