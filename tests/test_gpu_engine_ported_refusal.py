"""Gen 3 batch B00: the fail-closed ported list (gpu_engine/ported.py, gpu_engine/ported/b00_baseline.json) and its
host-admission check (gpu_engine/mechanics_guard.py: UnportedMechanics, require_ported_pool/team, ported_findings).

Four kinds of check:
- the loader refuses an unknown schema or key, a malformed id, a duplicate batch or admission, a bad retire, and an
  id outside the pool vocabulary;
- the B00 fragment's rows equal the literals below, each taken from the pinned simulator (file:line in comments);
- behaviour: pools carrying an unported id or matching a B00 conditional are refused, naming team, slot, id, rule;
  the December random-battle shapes (Soundproof with only Roar/Heal Bell/Perish Song, non-Ghost Curse, Brick Break
  without screens, Farfetch'd with Stick and no high-crit move) pass;
- the diagnostic harnesses (move_proof, effect_probe) do not import the list.

The B00 behaviour tests use the B00 fragment alone (other batches' fragments admit more ids as they land).
"""
import ast
import json
from pathlib import Path
import unittest
from unittest import mock

from gpu_engine import ported

ROOT = Path(__file__).resolve().parents[1]
FRAGMENT = ROOT / 'gpu_engine' / 'ported' / 'b00_baseline.json'
FULL_VOCABULARY_FIXTURE = ROOT / 'tests' / 'fixtures' / 'kernel_witness' / 'part1_pool_metadata.json'
TEST = 'tests/test_gpu_engine_ported_refusal.py'


def b00_doc():
    return json.loads(FRAGMENT.read_text(encoding='utf-8'))


def b00():
    return ported.build([(FRAGMENT.name, b00_doc())])


def fragment(batch, **parts):
    doc = {'schema': ported.SCHEMA, 'batch': batch, 'moves': [], 'abilities': [], 'items': [],
           'noop': {'moves': [], 'abilities': [], 'items': []}, 'conditional': [], 'retires': []}
    doc.update(parts)
    return doc


def entry(name, source='data/moves.ts:1'):
    return {'id': name, 'family': 'X', 'source': source, 'test': TEST}


# ---------------------------------------------------------------------------------------------------------------
# B00 rows (simulator literals).
# ---------------------------------------------------------------------------------------------------------------

# Census IMPL moves verified in the worktree (174 listed; Sing and Hyper Voice are B00 conditionals, so 176 IMPL).
IMPL_MOVES = frozenset((
    'aerialace aeroblast agility aircutter amnesia ancientpower aromatherapy attract barrier batonpass bellydrum '
    'blastburn blizzard block bodyslam bonemerang bulkup calmmind charm counter crabhammer crosschop crunch cut '
    'destinybond detect doubleteam doubleedge dragonclaw dragondance dragonrage drillpeck dynamicpunch earthquake '
    'eggbomb encore endure explosion extremespeed facade feintattack fireblast firepunch flail flamethrower flash '
    'focuspunch frenzyplant frustration gigadrain gust hail haze headbutt healbell hiddenpower hornattack howl '
    'hydrocannon hydropump hyperbeam hypnosis icebeam icepunch icywind irondefense irontail karatechop knockoff '
    'leafblade leechseed leer lovelykiss machpunch magicalleaf meanlook meditate megakick megapunch megahorn '
    'meteormash milkdrink mirrorcoat moonlight morningsun mudshot mudslap needlearm nightshade overheat painsplit '
    'payday peck perishsong poisonpowder pound protect psybeam psychic psychoboost pursuit quickattack raindance '
    'rapidspin razorleaf recover refresh rest return reversal roar rockslide rocksmash rockthrow rocktomb sacredfire '
    'sandstorm scratch seismictoss selfdestruct shadowball shadowpunch shockwave signalbeam silverwind skyuppercut '
    'slackoff slam slash sleeppowder sleeptalk sludgebomb softboiled solarbeam sonicboom spiderweb spikes spore '
    'steelwing strength struggle stunspore submission substitute sunnyday superpower surf swagger swift swordsdance '
    'synthesis tackle tailglow takedown thunder thunderpunch thunderwave thunderbolt toxic transform trick vinewhip '
    'visegrip vitalthrow volttackle watergun waterpulse waterfall whirlwind willowisp wingattack wish wrap yawn'
).split())
# The 16 typed Hidden Power ids: data/mods/gen5/moves.ts:391-454 (inherit, basePower 70), no gen3/gen4 entry.
HIDDEN_POWER_ALIASES = {
    'hiddenpowerbug': 'data/mods/gen5/moves.ts:391', 'hiddenpowerdark': 'data/mods/gen5/moves.ts:395',
    'hiddenpowerdragon': 'data/mods/gen5/moves.ts:399', 'hiddenpowerelectric': 'data/mods/gen5/moves.ts:403',
    'hiddenpowerfighting': 'data/mods/gen5/moves.ts:407', 'hiddenpowerfire': 'data/mods/gen5/moves.ts:411',
    'hiddenpowerflying': 'data/mods/gen5/moves.ts:415', 'hiddenpowerghost': 'data/mods/gen5/moves.ts:419',
    'hiddenpowergrass': 'data/mods/gen5/moves.ts:423', 'hiddenpowerground': 'data/mods/gen5/moves.ts:427',
    'hiddenpowerice': 'data/mods/gen5/moves.ts:431', 'hiddenpowerpoison': 'data/mods/gen5/moves.ts:435',
    'hiddenpowerpsychic': 'data/mods/gen5/moves.ts:439', 'hiddenpowerrock': 'data/mods/gen5/moves.ts:443',
    'hiddenpowersteel': 'data/mods/gen5/moves.ts:447', 'hiddenpowerwater': 'data/mods/gen5/moves.ts:451',
}
IMPL_ABILITIES = frozenset((
    'drizzle speedboost battlearmor damp limber sandveil static voltabsorb waterabsorb oblivious cloudnine '
    'compoundeyes insomnia colorchange immunity flashfire shielddust owntempo suctioncups intimidate shadowtag '
    'roughskin wonderguard levitate effectspore synchronize clearbody naturalcure serenegrace swiftswim chlorophyll '
    'hugepower poisonpoint innerfocus magmaarmor waterveil magnetpull sandstream pressure thickfat earlybird '
    'flamebody keeneye hypercutter truant hustle cutecharm plus minus forecast stickyhold shedskin guts marvelscale '
    'liquidooze overgrow blaze torrent swarm rockhead drought arenatrap vitalspirit whitesmoke purepower shellarmor '
    'airlock'
).split())
IMPL_ITEMS = frozenset(('silkscarf twistedspoon choiceband leftovers lumberry whiteherb mentalherb thickclub '
                        'lightball souldew liechiberry petayaberry salacberry').split())
NOOP_MOVES = {
    'splash': 'data/moves.ts:17692',          # onTryHit: this.add('-nothing') only (data/moves.ts:17708-17710)
    'teleport': 'data/mods/gen7/moves.ts:1025',  # selfSwitch: false, onTry: false (data/mods/gen7/moves.ts:1028-1029)
}
NOOP_ABILITIES = {
    'stench': 'data/mods/gen4/abilities.ts:473',        # onModifyMove: undefined (:475)
    'illuminate': 'data/mods/gen8/abilities.ts:482',    # onTryBoost, onModifyMove: undefined (:484-485)
    'runaway': 'data/mods/gen8/abilities.ts:856',       # inherit; base has no handler (data/abilities.ts:3950-3955)
    'pickup': 'data/mods/gen4/abilities.ts:347',        # onResidual: undefined (:349)
    'lightningrod': 'data/mods/gen3/abilities.ts:125',  # onFoeRedirectTarget only; onTryHit removed gen4:269-273
}
# The 54 Gen 3 items with no battle handler (input census: 20 onEat:false berries, 12 legal balls, 5 fossils,
# 6 stones, Dragon Scale, Up-Grade, Enigma Berry and 8 unobtainable balls).
NOOP_ITEMS = frozenset((
    'belueberry blukberry clawfossil cornnberry diveball domefossil dragonscale durinberry firestone friendball '
    'greatball grepaberry helixfossil hondewberry kelpsyberry leafstone luxuryball magostberry masterball moonstone '
    'nanabberry nestball netball nomelberry oldamber pamtreberry pinapberry pokeball pomegberry premierball '
    'qualotberry rabutaberry razzberry repeatball rootfossil spelonberry sunstone tamatoberry thunderstone timerball '
    'ultraball upgrade waterstone watmelberry wepearberry enigmaberry fastball heavyball levelball loveball lureball '
    'moonball safariball sportball'
).split())
# Gen 3 moves with flags.sound other than Roar, Heal Bell and Perish Song (blocked by name in the engine):
# data/mods/gen5/moves.ts grasswhistle :315, growl :330, hypervoice :469, metalsound :556, screech :747, sing :764,
# snore :814, supersonic :893, uproar :945.
SOUND_MOVES = frozenset(('grasswhistle growl hypervoice metalsound screech sing snore supersonic uproar').split())
# Gen 3 moves with critRatio: 2 (data/moves.ts aeroblast :190, aircutter :245, blazekick :1439, crabhammer :3141,
# crosschop :3186, karatechop :9889, leafblade :10152, poisontail :13558, razorleaf :14761, razorwind :14806,
# skyattack :16664, slash :16850; every other critRatio 2 entry there has num > 354).
HIGH_CRIT = frozenset(('aeroblast aircutter blazekick crabhammer crosschop karatechop leafblade poisontail '
                       'razorleaf razorwind skyattack slash').split())
# Gen 3 OHKO moves (census family D08: Fissure data/moves.ts:5519, Guillotine :8007, Horn Drill :8985,
# Sheer Cold data/mods/gen6/moves.ts:109).
OHKO = frozenset(('fissure guillotine horndrill sheercold').split())
# Expected conditionals: (kind, id) -> (invalid_with, holder clauses), each from the cited simulator lines.
CONDITIONALS = {
    # data/mods/gen3/moves.ts:107-115: onTryHit removes the foe's reflect and lightscreen.
    ('move', 'brickbreak'): ((('move', frozenset({'reflect', 'lightscreen'})),), ()),
    # data/abilities.ts:4436-4442 (Gen 3 view: data/mods/gen7/abilities.ts:98-104, data/mods/gen5/abilities.ts:90-93).
    ('ability', 'soundproof'): ((('move', SOUND_MOVES),), ()),
    ('move', 'sing'): ((('ability', frozenset({'soundproof'})),), ()),        # data/mods/gen5/moves.ts:762-765
    ('move', 'hypervoice'): ((('ability', frozenset({'soundproof'})),), ()),  # data/mods/gen5/moves.ts:467-470
    # data/mods/gen4/moves.ts:268-288: !source.hasType('Ghost') selects the non-Ghost form.
    ('move', 'curse'): ((), (dict(types={'ghost'}), dict(abilities={'colorchange'}), dict(abilities={'trace'}),
                             dict(moves_any={'transform'}))),
    # data/mods/gen4/items.ts:431-437: critRatio + 2 when user.species.id === 'farfetchd'.
    ('item', 'stick'): ((), (dict(species={'farfetchd'}, moves_any=HIGH_CRIT), dict(moves_any={'transform'}),
                             dict(moves_any={'trick'}))),
    ('move', 'trick'): ((), (dict(species={'farfetchd'}),)),
    # data/abilities.ts:4683-4689 onTryHit move.ohko; onDamage removed at data/mods/gen4/abilities.ts:493-497.
    ('ability', 'sturdy'): ((('move', OHKO),), ()),
}


def clause(**fields):
    return ported.Clause(*(frozenset(fields[f]) if f in fields else None for f in ported.Clause._fields))


class LoaderTests(unittest.TestCase):
    def test_unknown_schema_is_refused(self):
        doc = fragment('X', moves=[entry('tackle')])
        doc['schema'] = 'pokezero.ported.fragment.v0'
        with self.assertRaisesRegex(ported.PortedFragmentError, 'unknown schema'):
            ported.build([('x.json', doc)])

    def test_unknown_keys_and_malformed_ids_are_refused(self):
        with self.assertRaisesRegex(ported.PortedFragmentError, 'unknown fragment keys'):
            ported.build([('x.json', dict(fragment('X'), extra=1))])
        with self.assertRaisesRegex(ported.PortedFragmentError, 'malformed id'):
            ported.build([('x.json', fragment('X', moves=[entry('Tackle')]))])
        with self.assertRaisesRegex(ported.PortedFragmentError, 'unknown holder clause'):
            ported.build([('x.json', fragment('X', conditional=[
                {'id': 'curse', 'kind': 'move', 'invalid_if_holder': [{'colour': ['red']}], 'reason': 'r'}]))])
        with self.assertRaisesRegex(ported.PortedFragmentError, 'invalid_with or invalid_if_holder'):
            ported.build([('x.json', fragment('X', conditional=[{'id': 'curse', 'kind': 'move', 'reason': 'r'}]))])

    def test_empty_list_is_refused(self):
        with self.assertRaisesRegex(ported.PortedFragmentError, 'no ported fragments'):
            ported.build([])

    def test_duplicates_are_refused(self):
        with self.assertRaisesRegex(ported.PortedFragmentError, 'admitted twice'):
            ported.build([('a.json', fragment('A', moves=[entry('tackle')])),
                          ('b.json', fragment('B', moves=[entry('tackle')]))])
        with self.assertRaisesRegex(ported.PortedFragmentError, 'admitted twice'):
            ported.build([('a.json', fragment('A', moves=[entry('tackle')],
                                              noop={'moves': [entry('tackle')]}))])
        with self.assertRaisesRegex(ported.PortedFragmentError, 'declared by two fragments'):
            ported.build([('a.json', fragment('A')), ('b.json', fragment('A'))])
        rule = {'id': 'curse', 'kind': 'move', 'invalid_if_holder': [{'types': ['ghost']}], 'reason': 'r'}
        with self.assertRaisesRegex(ported.PortedFragmentError, 'two conditionals'):
            ported.build([('a.json', fragment('A', conditional=[rule, dict(rule)]))])

    def test_retires_turn_a_conditional_unconditional_and_bad_retires_are_refused(self):
        rule = {'id': 'brickbreak', 'kind': 'move', 'invalid_with': {'moves': ['reflect']}, 'reason': 'r'}
        base = ('a.json', fragment('A', conditional=[rule]))
        kept = ported.build([base])
        self.assertIn('brickbreak', kept.moves)
        self.assertEqual([(r.batch, r.id) for r in kept.rules], [('A', 'brickbreak')])
        fixed = ported.build([base, ('m.json', fragment('M', moves=[entry('reflect')], retires=['A:brickbreak']))])
        self.assertIn('brickbreak', fixed.moves)
        self.assertEqual(fixed.rules, ())
        self.assertEqual(fixed.retired, (('A', 'brickbreak'),))
        with self.assertRaisesRegex(ported.PortedFragmentError, 'exactly 1 required'):
            ported.build([base, ('m.json', fragment('M', retires=['A:curse']))])
        with self.assertRaisesRegex(ported.PortedFragmentError, 'retires its own'):
            ported.build([('a.json', fragment('A', conditional=[rule], retires=['A:brickbreak']))])
        with self.assertRaisesRegex(ported.PortedFragmentError, 'retired twice'):
            ported.build([base, ('m.json', fragment('M', retires=['A:brickbreak'])),
                          ('n.json', fragment('N', retires=['A:brickbreak']))])

    def test_a_conditional_admits_an_unlisted_id_and_attaches_to_a_listed_one(self):
        listed = ported.build([('a.json', fragment('A', items=[entry('blackglasses')], conditional=[
            {'id': 'blackglasses', 'kind': 'item', 'invalid_if_holder': [{'moves_any': ['pursuit']}], 'reason': 'r'}]))])
        self.assertIn('blackglasses', listed.items)
        self.assertEqual(len(listed.rules), 1)
        self.assertEqual(listed.entries[0].id, 'blackglasses')

    def test_vocabulary_check_refuses_an_unknown_id(self):
        plist = ported.build([('a.json', fragment('A', moves=[entry('tackle')]))])
        vocabulary = dict(moves=['_none', 'tackle'], abilities=['_none'], items=['_none'], species=['_none'],
                          types=['_none'])
        plist.check_vocabulary(vocabulary)
        with self.assertRaisesRegex(ported.PortedFragmentError, 'not vocabulary ids'):
            plist.check_vocabulary(dict(vocabulary, moves=['_none', 'pound']))

    def test_digest_tracks_fragment_content(self):
        a = ported.build([('a.json', fragment('A', moves=[entry('tackle')]))])
        b = ported.build([('a.json', fragment('A', moves=[entry('tackle', 'data/moves.ts:2')]))])
        self.assertNotEqual(a.digest, b.digest)
        self.assertEqual(len(a.digest), 64)

    def test_the_repository_list_loads_with_b00(self):
        plist = ported.load()
        self.assertIn('B00', plist.batches)
        self.assertEqual(ported.PORTED_DIGEST, plist.digest)
        self.assertLessEqual(IMPL_MOVES, ported.MOVES)


class B00RowTests(unittest.TestCase):
    def setUp(self):
        self.doc = b00_doc()
        self.plist = b00()

    def test_schema_and_batch(self):
        self.assertEqual(self.doc['schema'], 'pokezero.ported.fragment.v1')
        self.assertEqual(self.doc['batch'], 'B00')
        self.assertEqual(self.doc['retires'], [])

    def test_listed_moves_are_the_census_impl_moves_and_the_hidden_power_aliases(self):
        listed = {e['id']: e for e in self.doc['moves']}
        self.assertEqual(set(listed), IMPL_MOVES | set(HIDDEN_POWER_ALIASES))
        self.assertEqual(len(IMPL_MOVES), 174)
        for name, source in HIDDEN_POWER_ALIASES.items():
            self.assertEqual(listed[name]['source'], source, name)
        self.assertEqual(listed['hiddenpower']['source'], 'data/mods/gen3/moves.ts:348')

    def test_listed_abilities_and_items(self):
        self.assertEqual({e['id'] for e in self.doc['abilities']}, IMPL_ABILITIES)
        self.assertEqual(len(IMPL_ABILITIES), 67)
        self.assertEqual({e['id'] for e in self.doc['items']}, IMPL_ITEMS)
        self.assertEqual(len(IMPL_ITEMS), 13)

    def test_noop_rows(self):
        self.assertEqual({e['id']: e['source'] for e in self.doc['noop']['moves']}, NOOP_MOVES)
        self.assertEqual({e['id']: e['source'] for e in self.doc['noop']['abilities']}, NOOP_ABILITIES)
        self.assertEqual({e['id'] for e in self.doc['noop']['items']}, NOOP_ITEMS)
        self.assertEqual(len(NOOP_ITEMS), 54)
        self.assertEqual(self.plist.noop_items, NOOP_ITEMS)

    def test_refused_ids_stay_out(self):
        # Mail (Trick must fail on it, data/items.ts:3766-3769), Berry Juice (data/mods/gen3/items.ts:24) and the
        # Past items keep handlers the engine does not run; Trace and Rain Dish are PARTIAL/MISSING abilities.
        for name in ('mail', 'berryjuice', 'berry', 'berserkgene', 'pinkbow', 'polkadotbow', 'quickclaw',
                     'sitrusberry', 'scopelens', 'luckypunch', 'brightpowder'):
            self.assertNotIn(name, self.plist.items, name)
        for name in ('trace', 'raindish'):
            self.assertNotIn(name, self.plist.abilities, name)
        for name in ('absorb', 'fly', 'growl', 'reflect', 'lightscreen', 'blazekick', 'poisontail', 'razorwind',
                     'skyattack', 'fissure', 'taunt', 'thief', 'bulletseed'):
            self.assertNotIn(name, self.plist.moves, name)

    def test_every_row_cites_a_simulator_source(self):
        import re
        pattern = re.compile(r'data/(mods/gen[3-9]/)?(moves|abilities|items)\.ts:\d+\Z')
        rows = (self.doc['moves'] + self.doc['abilities'] + self.doc['items'] + self.doc['noop']['moves']
                + self.doc['noop']['abilities'] + self.doc['noop']['items'] + self.doc['conditional'])
        for row in rows:
            self.assertRegex(row['source'], pattern, row['id'])

    def test_conditionals_match_the_simulator(self):
        got = {(r.kind, r.id): (r.invalid_with, r.invalid_if_holder) for r in self.plist.rules}
        want = {key: (tuple(with_), tuple(clause(**c) for c in holder)) for key, (with_, holder) in CONDITIONALS.items()}
        self.assertEqual(got, want)
        for name in ('brickbreak', 'sing', 'hypervoice', 'curse'):
            self.assertIn(name, self.plist.moves)
        self.assertIn('soundproof', self.plist.abilities)
        self.assertIn('sturdy', self.plist.abilities)
        self.assertIn('stick', self.plist.items)

    def test_every_id_is_a_gen3_vocabulary_id(self):
        if not FULL_VOCABULARY_FIXTURE.exists():
            self.skipTest('pool metadata fixture is absent')
        vocabulary = json.loads(FULL_VOCABULARY_FIXTURE.read_text(encoding='utf-8'))['vocabulary']
        if len(vocabulary.get('moves', ())) < 300:
            self.skipTest('fixture vocabulary is not the full Gen 3 vocabulary')
        self.plist.check_vocabulary(vocabulary)


def vocabulary_for(plist, *extra):
    ids = {key: set(v) for key, v in plist.referenced_ids().items()}
    for key, name in extra:
        ids[key].add(name)
    ids['types'].update({'normal', 'ghost', 'flying', 'water', 'psychic'})
    ids['species'].update({'snorlax', 'gengar', 'farfetchd', 'kecleon', 'ditto'})
    return {key: ['_none', *sorted(names - {'_none'})] for key, names in ids.items()}


EXTRA = (('moves', 'absorb'), ('moves', 'fly'), ('items', 'mail'), ('items', 'berryjuice'), ('abilities', 'trace'),
         ('moves', 'reflect'), ('moves', 'growl'), ('moves', 'fissure'))


class Pool:
    """Builds ported.Member rows from names."""

    def __init__(self, plist):
        self.vocabulary = vocabulary_for(plist, *EXTRA)

    def index(self, key, name):
        return self.vocabulary[key].index(name)

    def member(self, team, slot, *, species='snorlax', types=('normal',), moves=('tackle',), item='_none',
               ability='_none'):
        types = tuple(types) + ('_none',) * (2 - len(types))
        moves = tuple(moves) + ('_none',) * (4 - len(moves))
        return ported.Member(team, slot, self.index('species', species), tuple(self.index('types', t) for t in types),
                             tuple(self.index('moves', m) for m in moves), self.index('items', item),
                             self.index('abilities', ability))


class B00BehaviourTests(unittest.TestCase):
    def setUp(self):
        self.plist = b00()
        self.pool = Pool(self.plist)

    def findings(self, *members):
        return ported.unported(members, self.pool.vocabulary, ported=self.plist)

    def test_admitted_team_passes(self):
        m = self.pool.member
        self.assertEqual(self.findings(
            m(0, 0, moves=('bodyslam', 'curse', 'rest', 'sleeptalk'), item='leftovers', ability='thickfat'),
            m(0, 1, moves=('hiddenpowerfire', 'splash', 'teleport'), item='enigmaberry', ability='runaway'),
            m(1, 0, moves=('brickbreak', 'earthquake'), item='choiceband', ability='lightningrod')), ())

    def test_absorb_fly_and_mail_are_refused_by_name(self):
        m = self.pool.member
        got = self.findings(m(3, 2, moves=('absorb', 'tackle')), m(4, 5, moves=('fly',)), m(5, 1, item='mail'),
                            m(6, 0, item='berryjuice'), m(7, 3, ability='trace'))
        self.assertEqual(got, (ported.Finding(3, 2, 'move', 'absorb', 'unported'),
                               ported.Finding(4, 5, 'move', 'fly', 'unported'),
                               ported.Finding(5, 1, 'item', 'mail', 'unported'),
                               ported.Finding(6, 0, 'item', 'berryjuice', 'unported'),
                               ported.Finding(7, 3, 'ability', 'trace', 'unported')))

    def test_growl_or_sing_with_soundproof_is_refused(self):
        m = self.pool.member
        growl = self.findings(m(0, 0, moves=('growl',)), m(1, 0, ability='soundproof'))
        self.assertIn(ported.Finding(0, 0, 'move', 'growl', 'unported'), growl)
        self.assertIn(ported.Finding(1, 0, 'ability', 'soundproof', 'B00:soundproof:invalid_with:move:growl'), growl)
        sing = self.findings(m(0, 0, moves=('sing',)), m(9, 4, ability='soundproof'))
        self.assertEqual(sing, (ported.Finding(0, 0, 'move', 'sing', 'B00:sing:invalid_with:ability:soundproof'),
                                ported.Finding(9, 4, 'ability', 'soundproof', 'B00:soundproof:invalid_with:move:sing')))
        voice = self.findings(m(0, 0, moves=('hypervoice',)), m(1, 0, ability='soundproof'))
        self.assertIn(ported.Finding(0, 0, 'move', 'hypervoice', 'B00:hypervoice:invalid_with:ability:soundproof'),
                      voice)

    def test_soundproof_with_the_random_battle_sound_moves_passes(self):
        m = self.pool.member
        self.assertEqual(self.findings(m(0, 0, moves=('roar', 'healbell', 'perishsong'), ability='soundproof'),
                                       m(1, 0, moves=('roar',))), ())
        self.assertEqual(self.findings(m(0, 0, moves=('sing',))), ())

    def test_curse_on_a_ghost_or_colour_changer_is_refused(self):
        m = self.pool.member
        self.assertEqual(self.findings(m(0, 0, species='gengar', types=('ghost',), moves=('curse',))),
                         (ported.Finding(0, 0, 'move', 'curse', 'B00:curse:invalid_if_holder[0]'),))
        self.assertEqual(self.findings(m(0, 1, species='kecleon', moves=('curse',), ability='colorchange')),
                         (ported.Finding(0, 1, 'move', 'curse', 'B00:curse:invalid_if_holder[1]'),))
        self.assertEqual(self.findings(m(0, 2, species='ditto', moves=('curse', 'transform'))),
                         (ported.Finding(0, 2, 'move', 'curse', 'B00:curse:invalid_if_holder[3]'),))
        # A Ghost without Curse, and a non-Ghost with Curse, pass.
        self.assertEqual(self.findings(m(0, 0, species='gengar', types=('ghost',), moves=('shadowball',)),
                                       m(0, 1, moves=('curse',))), ())

    def test_brick_break_with_reflect_is_refused(self):
        m = self.pool.member
        got = self.findings(m(0, 0, moves=('brickbreak',)), m(7, 1, moves=('reflect',)))
        self.assertIn(ported.Finding(0, 0, 'move', 'brickbreak', 'B00:brickbreak:invalid_with:move:reflect'), got)
        self.assertIn(ported.Finding(7, 1, 'move', 'reflect', 'unported'), got)

    def test_farfetchd_with_stick_and_slash_is_refused(self):
        m = self.pool.member
        self.assertEqual(self.findings(m(0, 0, species='farfetchd', types=('normal', 'flying'),
                                         moves=('slash', 'swordsdance'), item='stick')),
                         (ported.Finding(0, 0, 'item', 'stick', 'B00:stick:invalid_if_holder[0]'),))
        # The random-battle Farfetch'd (no high-crit move) passes.
        self.assertEqual(self.findings(m(0, 0, species='farfetchd', types=('normal', 'flying'),
                                         moves=('agility', 'hiddenpowerground', 'return', 'swordsdance'),
                                         item='stick', ability='innerfocus')), ())
        # Stick on a Trick or Transform user can reach a Farfetch'd; a Farfetch'd with Trick can take it.
        self.assertEqual(self.findings(m(0, 0, moves=('trick',), item='stick')),
                         (ported.Finding(0, 0, 'item', 'stick', 'B00:stick:invalid_if_holder[2]'),))
        self.assertEqual(self.findings(m(0, 0, species='ditto', moves=('transform',), item='stick')),
                         (ported.Finding(0, 0, 'item', 'stick', 'B00:stick:invalid_if_holder[1]'),))
        self.assertEqual(self.findings(m(0, 0, species='farfetchd', moves=('trick', 'slash'))),
                         (ported.Finding(0, 0, 'move', 'trick', 'B00:trick:invalid_if_holder[0]'),))
        # A Trick user without Stick (the random-battle Choice Band Trick sets) passes.
        self.assertEqual(self.findings(m(0, 0, moves=('trick', 'return'), item='choiceband')), ())

    def test_sturdy_with_an_ohko_move_is_refused(self):
        m = self.pool.member
        got = self.findings(m(0, 0, ability='sturdy'), m(1, 0, moves=('fissure',)))
        self.assertIn(ported.Finding(0, 0, 'ability', 'sturdy', 'B00:sturdy:invalid_with:move:fissure'), got)
        self.assertEqual(self.findings(m(0, 0, ability='sturdy', moves=('explosion', 'rockslide'))), ())

    def test_out_of_range_index_is_refused(self):
        bad = ported.Member(0, 0, 0, (0, 0), (10 ** 6, 0, 0, 0), 0, 0)
        with self.assertRaisesRegex(ported.PortedFragmentError, 'outside the vocabulary'):
            ported.unported([bad], self.pool.vocabulary, ported=self.plist)

    def test_members_from_arrays_reads_the_pool_layout(self):
        p = self.pool
        arrays = dict(species=[[p.index('species', 'snorlax'), p.index('species', 'gengar')]],
                      types=[[[p.index('types', 'normal'), 0], [p.index('types', 'ghost'), 0]]],
                      moves=[[[p.index('moves', 'curse'), 0, 0, 0], [p.index('moves', 'curse'), 0, 0, 0]]],
                      item=[[0, 0]], ability=[[0, 0]])
        rows = list(ported.members_from_arrays(arrays))
        self.assertEqual([(r.team, r.slot) for r in rows], [(0, 0), (0, 1)])
        self.assertEqual(ported.unported(rows, p.vocabulary, ported=self.plist),
                         (ported.Finding(0, 1, 'move', 'curse', 'B00:curse:invalid_if_holder[0]'),))
        with self.assertRaisesRegex(ported.PortedFragmentError, 'lack'):
            list(ported.members_from_arrays({k: v for k, v in arrays.items() if k != 'ability'}))


class GuardTests(unittest.TestCase):
    def setUp(self):
        from gpu_engine import mechanics_guard
        self.guard = mechanics_guard
        self.plist = b00()
        self.pool = Pool(self.plist)
        self.metadata = {'vocabulary': self.pool.vocabulary}
        patcher = mock.patch.object(ported, 'load', return_value=self.plist)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_refusal_is_an_engine_mechanics_mismatch_carrying_context(self):
        m = self.pool.member
        with self.assertRaises(self.guard.UnportedMechanics) as caught:
            self.guard.require_ported_team([m(0, 3, moves=('fly',))], self.metadata, context='unit:b00')
        exc = caught.exception
        self.assertIsInstance(exc, self.guard.EngineMechanicsMismatch)
        self.assertEqual(exc.context, 'unit:b00')
        self.assertEqual(exc.findings, (ported.Finding(0, 3, 'move', 'fly', 'unported'),))
        self.assertIn("team 0 slot 3 move 'fly' (unported)", str(exc))
        self.assertTrue(str(exc).startswith('unit:b00: '))

    def test_admitted_team_returns_the_digest(self):
        m = self.pool.member
        self.assertEqual(self.guard.require_ported_team([m(0, 0)], self.metadata, context='unit:b00'),
                         self.plist.digest)
        self.assertEqual(self.guard.ported_findings([m(0, 0, item='mail')], self.metadata, context='unit:b00'),
                         (ported.Finding(0, 0, 'item', 'mail', 'unported'),))

    def test_pool_arrays_are_checked(self):
        p = self.pool
        arrays = dict(species=[[p.index('species', 'snorlax')]], types=[[[p.index('types', 'normal'), 0]]],
                      moves=[[[p.index('moves', 'absorb'), 0, 0, 0]]], item=[[0]], ability=[[0]])
        with self.assertRaises(self.guard.UnportedMechanics) as caught:
            self.guard.require_ported_pool(arrays, self.metadata, context='unit:pool')
        self.assertEqual(caught.exception.findings, (ported.Finding(0, 0, 'move', 'absorb', 'unported'),))
        with self.assertRaises(self.guard.EngineMechanicsMismatch):
            self.guard.require_ported_pool(object(), self.metadata, context='unit:pool')

    def test_vocabulary_or_fragment_faults_refuse_admission(self):
        m = self.pool.member
        short = {'vocabulary': dict(self.pool.vocabulary, items=['_none', 'leftovers'])}
        with self.assertRaisesRegex(self.guard.EngineMechanicsMismatch, 'not vocabulary ids'):
            self.guard.require_ported_team([m(0, 0)], short, context='unit:vocab')
        with mock.patch.object(ported, 'load', side_effect=ported.PortedFragmentError('x.json: bad')):
            with self.assertRaisesRegex(self.guard.EngineMechanicsMismatch, 'ported list cannot be admitted'):
                self.guard.require_ported_team([m(0, 0)], self.metadata, context='unit:frag')

    def test_build_admitted_prepared_checks_the_pool_after_the_pre_b00_checks_and_records_the_digest(self):
        # The ported check runs after every check that existed before B00 (pool receipt, December mechanics and
        # belief source, all inside or before compile_admitted_tables) and before the Prepared is built.
        tree = ast.parse((ROOT / 'gpu_engine' / 'mechanics_guard.py').read_text(encoding='utf-8'))
        build = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'build_admitted_prepared')
        calls = [n for n in ast.walk(build) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        lines = {}
        for n in ast.walk(build):
            if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute)):
                name = n.func.id if isinstance(n.func, ast.Name) else n.func.attr
                lines.setdefault(name, []).append(n.lineno)
        self.assertEqual(len(lines['require_ported_pool']), 1)
        ported_line = lines['require_ported_pool'][0]
        for earlier in ('_pool', 'compile_admitted_tables', 'require_pool_engine_mechanics',
                        'require_engine_belief_source'):
            self.assertLess(max(lines[earlier]), ported_line, earlier)
        self.assertLess(ported_line, min(lines['Prepared']))
        record = next(c for c in calls if c.func.id == '_PreparedAdmissionRecord')
        self.assertIn('ported_digest', {k.arg for k in record.keywords})
        check = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'require_admitted_prepared')
        self.assertIn('ported_digest', {n.func.id for n in ast.walk(check)
                                        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)})
        self.assertEqual(self.guard._PreparedAdmissionRecord._field_defaults, {'ported_digest': ''})

    def constructor_pool(self, metadata, *, receipt_sha256=None):
        """A real ConstructorPool (read-only numpy arrays, receipt as load_constructor_pool writes it) holding one
        member with the unported move Absorb. ``receipt_sha256`` replaces the receipt digest (a mismatched receipt)."""
        import hashlib
        from types import MappingProxyType
        import numpy as np
        from gpu_engine import source_provenance as sp
        p = self.pool
        values = dict(species=[[p.index('species', 'snorlax')]], types=[[[p.index('types', 'normal'), 0]]],
                      moves=[[[p.index('moves', 'absorb'), 0, 0, 0]]], item=[[0]], ability=[[0]])
        arrays, descriptions = {}, {}
        for name, value in values.items():
            built = np.asarray(value, dtype=np.int32)
            raw = built.tobytes()
            arrays[name] = np.frombuffer(raw, dtype=built.dtype).reshape(built.shape)
            descriptions[name] = dict(shape=list(built.shape), dtype=str(built.dtype),
                                      sha256=hashlib.sha256(raw).hexdigest())
        receipt = dict(schema='pokezero.constructor-pool.v1', pool_sha256='a' * 64,
                       metadata_sha256=sp._sha(metadata), arrays=descriptions)
        return sp.ConstructorPool(MappingProxyType(arrays), sp._json(metadata), sp._json(receipt),
                                  sp._sha(receipt) if receipt_sha256 is None else receipt_sha256)

    def build(self, pool):
        from types import SimpleNamespace as NS
        return self.guard.build_admitted_prepared(NS(source=None), NS(metadata=None), pool, source_commit='e' * 40,
                                                  context='unit:order')

    def test_mismatched_receipt_with_an_unported_move_gets_the_receipt_refusal(self):
        # The pool carries Absorb (unported), so with a good receipt the ported check refuses it ...
        good = self.constructor_pool(self.metadata)
        with self.assertRaises(self.guard.UnportedMechanics) as caught:
            self.guard.require_ported_pool(good, self.metadata, context='unit:order')
        self.assertEqual(caught.exception.findings, (ported.Finding(0, 0, 'move', 'absorb', 'unported'),))
        # ... but with a mismatched receipt the caller gets the receipt refusal it got before B00, and the ported
        # check never runs.
        bad = self.constructor_pool(self.metadata, receipt_sha256='f' * 64)
        with mock.patch.object(self.guard, 'require_ported_pool',
                               side_effect=AssertionError('ported check ran before the receipt was verified')):
            with self.assertRaisesRegex(ValueError, r'\ACONSTRUCTOR_POOL_RECEIPT_CHANGED\Z') as caught:
                self.build(bad)
        self.assertNotIsInstance(caught.exception, self.guard.EngineMechanicsMismatch)

    def test_pre_b00_mechanics_refusal_comes_before_the_ported_refusal(self):
        # Good receipt, unported Absorb, and metadata declaring no mechanics revision: the pre-B00 December mechanics
        # refusal wins and the ported check never runs.
        pool = self.constructor_pool(self.metadata)
        with mock.patch.object(self.guard, 'require_ported_pool',
                               side_effect=AssertionError('ported check ran before the pre-B00 checks')):
            with self.assertRaisesRegex(self.guard.EngineMechanicsMismatch,
                                        'undeclared mechanics revision') as caught:
                self.build(pool)
        self.assertNotIsInstance(caught.exception, self.guard.UnportedMechanics)


class DiagnosticsStayUnguardedTests(unittest.TestCase):
    def test_move_proof_and_effect_probe_do_not_import_ported(self):
        for name in ('move_proof.py', 'effect_probe.py'):
            tree = ast.parse((ROOT / 'gpu_engine' / name).read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    self.assertFalse(any(a.name.split('.')[-1] == 'ported' for a in node.names), name)
                elif isinstance(node, ast.ImportFrom):
                    self.assertFalse((node.module or '').split('.')[-1] == 'ported', name)
                    self.assertFalse(any(a.name == 'ported' for a in node.names), name)


if __name__ == '__main__':
    unittest.main()
