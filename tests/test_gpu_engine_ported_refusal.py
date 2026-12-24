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

    def test_duplicate_json_keys_are_refused_not_last_value_wins(self):
        with self.assertRaisesRegex(ValueError, r"duplicate JSON key 'moves'"):
            ported.loads_fragment('{"schema": "pokezero.ported.fragment.v1", "batch": "X", "moves": [], "moves": []}')
        with self.assertRaisesRegex(ValueError, r"duplicate JSON key 'id'"):
            ported.loads_fragment('{"moves": [{"id": "tackle", "id": "absorb"}]}')
        self.assertEqual(ported.loads_fragment('{"a": {"b": 1}, "c": [{"b": 2}]}'), {'a': {'b': 1}, 'c': [{'b': 2}]})
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            text = json.dumps(fragment('X', moves=[entry('tackle')]))
            Path(folder, 'x.json').write_text(text[:-1] + ', "moves": []}', encoding='utf-8')
            with self.assertRaisesRegex(ported.PortedFragmentError, r"x\.json: unreadable fragment .*duplicate JSON key 'moves'"):
                ported.load(folder)
            Path(folder, 'x.json').write_text(text, encoding='utf-8')
            self.assertIn('tackle', ported.load(folder).moves)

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
               ability='thickfat'):
        # A complete member by default: admission refuses a member without an ability (require_complete).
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
                      moves=[[[p.index('moves', 'absorb'), 0, 0, 0]]], item=[[0]],
                      ability=[[p.index('abilities', 'thickfat')]])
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
                      moves=[[[p.index('moves', 'absorb'), 0, 0, 0]]], item=[[0]],
                      ability=[[p.index('abilities', 'thickfat')]])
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


class MalformedPoolTests(unittest.TestCase):
    """Empty member collections and members without a species, ability or move are refused, never skipped."""

    def setUp(self):
        from gpu_engine import mechanics_guard
        self.guard = mechanics_guard
        self.plist = b00()
        self.pool = Pool(self.plist)
        self.metadata = {'vocabulary': self.pool.vocabulary}
        patcher = mock.patch.object(ported, 'load', return_value=self.plist)
        patcher.start()
        self.addCleanup(patcher.stop)

    def arrays(self, **override):
        p = self.pool
        arrays = dict(species=[[p.index('species', 'snorlax')]], types=[[[p.index('types', 'normal'), 0]]],
                      moves=[[[p.index('moves', 'tackle'), 0, 0, 0]]], item=[[0]],
                      ability=[[p.index('abilities', 'thickfat')]])
        arrays.update(override)
        return arrays

    def test_a_complete_pool_is_admitted(self):
        self.assertEqual(self.guard.require_ported_pool(self.arrays(), self.metadata, context='unit:ok'),
                         self.plist.digest)

    def test_empty_collections_are_refused(self):
        empty_pool = dict(species=[], types=[], moves=[], item=[], ability=[])
        empty_team = dict(species=[[]], types=[[]], moves=[[]], item=[[]], ability=[[]])
        for label, arrays, message in (
                ('no team', empty_pool, 'hold no team'),
                ('no member', empty_team, 'team 0 holds no member'),
                ('empty moves row', self.arrays(moves=[[[]]]), 'team 0 slot 0 moves must be a non-empty row'),
                ('empty types row', self.arrays(types=[[[]]]), 'team 0 slot 0 types must be a non-empty row')):
            with self.subTest(label):
                with self.assertRaisesRegex(ported.PortedFragmentError, message):
                    list(ported.members_from_arrays(arrays))
                with self.assertRaisesRegex(self.guard.EngineMechanicsMismatch, message) as caught:
                    self.guard.require_ported_pool(arrays, self.metadata, context='unit:empty')
                self.assertNotIsInstance(caught.exception, self.guard.UnportedMechanics)
        with self.assertRaisesRegex(ported.PortedFragmentError, 'empty member collection'):
            ported.unported([], self.pool.vocabulary, ported=self.plist, require_complete=True)
        with self.assertRaisesRegex(self.guard.EngineMechanicsMismatch, 'empty member collection'):
            self.guard.require_ported_team([], self.metadata, context='unit:empty')
        with self.assertRaisesRegex(self.guard.EngineMechanicsMismatch, 'empty member collection'):
            self.guard.ported_findings([], self.metadata, context='unit:empty')

    def test_members_without_species_ability_or_moves_are_refused(self):
        m = self.pool.member
        for label, member, message in (('no ability', m(2, 4, ability='_none'), 'team 2 slot 4: member lacks an ability'),
                                       ('no move', m(2, 4, moves=()), 'team 2 slot 4: member lacks any move'),
                                       ('no species', m(2, 4, species='_none'), 'team 2 slot 4: member lacks a species')):
            with self.subTest(label):
                with self.assertRaisesRegex(ported.PortedFragmentError, message):
                    ported.unported([m(0, 0), member], self.pool.vocabulary, ported=self.plist, require_complete=True)
                for check in (self.guard.require_ported_team, self.guard.ported_findings):
                    with self.assertRaisesRegex(self.guard.EngineMechanicsMismatch, message) as caught:
                        check([m(0, 0), member], self.metadata, context='unit:member')
                    self.assertNotIsInstance(caught.exception, self.guard.UnportedMechanics)
        # The same holes in pool arrays (index 0 is '_none'), through the pool admission path.
        for label, override, message in (('no ability', dict(ability=[[0]]), 'member lacks an ability'),
                                         ('no move', dict(moves=[[[0, 0, 0, 0]]]), 'member lacks any move'),
                                         ('no species', dict(species=[[0]]), 'member lacks a species')):
            with self.subTest(pool=label):
                with self.assertRaisesRegex(self.guard.EngineMechanicsMismatch, message):
                    self.guard.require_ported_pool(self.arrays(**override), self.metadata, context='unit:pool')

    def test_the_default_keeps_direct_rule_tests_on_partial_members(self):
        # Direct callers of ported.unported (the batch row tests) still judge rules on partial members; only the
        # admission entry points (mechanics_guard) pass require_complete=True.
        m = self.pool.member
        self.assertEqual(ported.unported([m(0, 0, ability='_none')], self.pool.vocabulary, ported=self.plist), ())


def _ids(kind, names):
    return frozenset((kind, n) for n in (names.split() if isinstance(names, str) else names))


# Every committed fragment under gpu_engine/ported/: its batch, every (kind, id) it admits (listed, noop, or by its own
# conditional) and its retirements. Literals, read from each fragment; a new fragment fails until it is added here.
FRAGMENT_DELTAS = {
    'a3.json': ('A3', _ids('ability', 'trace'), ()),
    # Gen 3 batch W20 (I3; X24 literal delta): Lansat Berry and Starf Berry, no retirement.
    'i3.json': ('W20', _ids('item', 'lansatberry starfberry'), ()),
    'b00_baseline.json': (
        'B00',
        _ids('move', IMPL_MOVES | set(HIDDEN_POWER_ALIASES) | set(NOOP_MOVES) | {'brickbreak', 'sing', 'hypervoice', 'curse'})
        | _ids('ability', IMPL_ABILITIES | set(NOOP_ABILITIES) | {'soundproof', 'sturdy'})
        | _ids('item', IMPL_ITEMS | NOOP_ITEMS | {'stick'}),
        ()),
    # Gen 3 batch W09 (I1): the five single-status cure berries, Persim Berry and Leppa Berry, no retirement.
    'i1.json': ('W09', _ids('item', 'cheriberry chestoberry pechaberry rawstberry aspearberry persimberry leppaberry'), ()),
    'm02.json': ('W02', _ids('move', 'fissure guillotine horndrill sheercold') | _ids('ability', 'sturdy'),
                 ('B00:sturdy',)),
    # Gen 3 batch W03: five of M11a's six moves (WIRE-RULINGS "W03 (five moves; Psywave deferred)"); its scope is
    # historical and stays exactly these five.
    'm11a.json': ('W03', _ids('move', 'eruption waterspout endeavor superfang falseswipe'), ()),
    # Gen 3 batch W03b (X24 literal delta): its own fragment admits exactly Psywave, completing M11a, and retires nothing.
    'm11a_psywave.json': ('W03b', _ids('move', 'psywave'), ()),
    # Gen 3 batch W15 (M11c; X24 literal delta): Magnitude, Present and Tri Attack, no retirement.
    'm11c.json': ('W15', _ids('move', 'magnitude present triattack'), ()),
    # Gen 3 batch W17 (M11d): the five special-damage moves, no retirement.
    'm11d.json': ('W17', _ids('move', 'lowkick furycutter highjumpkick jumpkick beatup'), ()),
    # Gen 3 batch W05 (M01): the fourteen multi-hit members and Double Kick (fifteen moves), no retirement.
    'm01.json': ('W05', _ids('move', 'armthrust barrage bonerush bulletseed cometpunch doublekick doubleslap furyattack furyswipes iciclespear pinmissile rockblast spikecannon triplekick twineedle'), ()),
    # Gen 3 batch W04 (M05): the four side-condition setters; Brick Break's B00 conditional is retired (its id stays admitted).
    'm05.json': ('W04', _ids('move', 'reflect lightscreen mist safeguard'), ('B00:brickbreak',)),
    # Gen 3 batch W13 (M09b): Ingrain, Memento, Nightmare; Curse's B00 Ghost-form conditional is retired (curse stays
    # admitted by B00's own conditional, as brickbreak did; the fragment does not list curse).
    'm09b.json': ('W13', _ids('move', 'ingrain memento nightmare'), ('B00:curse',)),
    # Gen 3 batch W06 (M03; X24 literal delta): the eight locked-move ids, each but Defense Curl also under its own
    # conditional (Focus Band / King's Rock refused until W21), no retirement, no shared admission.
    'm03.json': ('W06', _ids('move', 'thrash outrage petaldance rollout iceball defensecurl uproar bide'), ()),
    # Gen 3 batch W08 (M07): the two delayed attacks, no retirement.
    'm07.json': ('W08', _ids('move', 'doomdesire futuresight'), ()),
    # Gen 3 batch W10 (M08): Taunt, Torment, Disable, Imprison, Spite, Grudge; no retirement.
    'm08.json': ('W10', _ids('move', 'disable grudge imprison spite taunt torment'), ()),
    # Gen 3 batch W11 (M09a): Lock-On, Mind Reader, Foresight, Odor Sleuth and Minimize (conditional: refused beside the four
    # x2 moves until W07 refit); the four W02 OHKO conditionals are retired (their ids stay admitted by m02.json).
    'm09a.json': ('W11', _ids('move', 'lockon mindreader foresight odorsleuth minimize'),
                  ('W02:fissure', 'W02:guillotine', 'W02:horndrill', 'W02:sheercold')),
    # Gen 3 batch W14 (M09c): Charge, Mud Sport and Water Sport (Rage is admitted by rage_leppa.json), no retirement.
    'm09c.json': ('W14', _ids('move', 'charge mudsport watersport'), ()),
    # Gen 3 batch W16 (M09d): Stockpile, Spit Up and Swallow, no retirement.
    'm09d.json': ('W16', _ids('move', 'stockpile spitup swallow'), ()),
    # Gen 3 batch W12 (M11b, X24 literal delta): the six gated moves, no retirement. The vocabulary / simulator id of
    # Smelling Salts is 'smellingsalts' (data/moves.ts:17017; gated_moves.SMELLING_SALTS).
    'm11b.json': ('W12', _ids('move', 'dreameater fakeout revenge smellingsalts snore weatherball'), ()),
    # Gen 3 batch W21 (I4; X24 literal delta): the seven held items, and the 46 pure Focus Band / King's Rock conditionals
    # of W05 (15), W03 (5), W03b (1), W15 (3), W08 (2), W12 (6), W16 (1), RL (1), W06 (7) and W17 (5) retired.
    'i4.json': ('W21', _ids('item', 'brightpowder laxincense machobrace quickclaw focusband kingsrock shellbell'),
                ('W05:armthrust', 'W05:barrage', 'W05:bonerush', 'W05:bulletseed', 'W05:cometpunch', 'W05:doublekick',
                 'W05:doubleslap', 'W05:furyattack', 'W05:furyswipes', 'W05:iciclespear', 'W05:pinmissile',
                 'W05:rockblast', 'W05:spikecannon', 'W05:triplekick', 'W05:twineedle',
                 'W03:eruption', 'W03:waterspout', 'W03:endeavor', 'W03:superfang', 'W03:falseswipe',
                 'W03b:psywave', 'W15:magnitude', 'W15:present', 'W15:triattack',
                 'W08:doomdesire', 'W08:futuresight',
                 'W12:dreameater', 'W12:fakeout', 'W12:revenge', 'W12:smellingsalts', 'W12:snore', 'W12:weatherball',
                 'W16:spitup', 'RL:rage',
                 'W06:thrash', 'W06:outrage', 'W06:petaldance', 'W06:rollout', 'W06:iceball', 'W06:uproar', 'W06:bide',
                 'W17:lowkick', 'W17:furycutter', 'W17:highjumpkick', 'W17:jumpkick', 'W17:beatup')),
    # Gen 3 batch W18 (F-CRIT): Focus Energy, Scope Lens, Lucky Punch; the two B00 rules that kept Stick away from a
    # high-crit Farfetch'd are retired (stick and trick stay admitted by B00).
    'f_crit.json': ('W18', _ids('move', 'focusenergy') | _ids('item', 'scopelens luckypunch'),
                    ('B00:stick', 'B00:trick')),
    # Gen 3 batch W22 (I6): Metal Powder, no retirement.
    'i6.json': ('W22', _ids('item', 'metalpowder'), ()),
    # Gen 3 batch W26 (M13): the eight copy moves, no retirement.
    'm13.json': ('W26', _ids('move', 'mimic sketch roleplay skillswap conversion conversion2 camouflage psychup'), ()),
    # Gen 3 batch W27 (M15; X24 literal delta): Snatch and Magic Coat, no retirement (W04's m05 conditionals naming them
    # stay in place).
    'm15.json': ('W27', _ids('move', 'magiccoat snatch'), ()),
    'm16.json': ('M16', _ids('move', 'helpinghand followme'), ()),
    # Rage / Leppa batch (RL): one move and one item; Charge, the Sports and the status berries stay unported.
    'rage_leppa.json': ('RL', _ids('move', 'rage') | _ids('item', 'leppaberry'), ()),
    # Gen 3 batch W07 (M04; X24 literal delta): the seven two-turn moves, no retirement (W02's OHKO rules naming fly,
    # dig, dive and bounce beside Lock-On / Mind Reader stand: their Lock-On half is W11's).
    'm04.json': ('W07', _ids('move', 'fly dig dive bounce skullbash razorwind skyattack'), ()),
    # Gen 3 batch W19 (I2; X24 literal delta): the seven residual 10/4 berries, no retirement.
    'i2.json': ('W19', _ids('item', 'oranberry sitrusberry figyberry wikiberry magoberry aguavberry iapapaberry'), ()),
    # Gen 3 batch W24 (M10; X24 literal delta): Thief, Covet, Recycle and Mail, no retirement.
    'm10.json': ('W24', _ids('move', 'thief covet recycle') | _ids('item', 'mail'), ()),
    # Gen 3 batch W23 (A2; X24 literal delta): Rain Dish, no retirement.
    'a2.json': ('W23', _ids('ability', 'raindish'), ()),
    'r1.json': ('R1', _ids('move', 'blazekick dragonbreath ember flamewheel heatwave lick poisonfang poisonsting '
                                   'poisontail powdersnow secretpower sludge smog spark thundershock zapcannon astonish '
                                   'bite boneclub extrasensory hyperfang rollingkick stomp twister confusion dizzypunch '
                                   'acid aurorabeam bubble bubblebeam constrict crushclaw lusterpurge mistball '
                                   'muddywater octazooka metalclaw'), ()),
    'r2.json': ('R2', _ids('move', 'acidarmor cosmicpower growth harden sharpen withdraw cottonspore faketears '
                                   'featherdance kinesis sandattack scaryface smokescreen stringshot sweetscent tailwhip '
                                   'tickle poisongas confuseray flatter sweetkiss teeterdance bind clamp firespin sandtomb '
                                   'whirlpool growl metalsound screech grasswhistle supersonic'), ()),
    'r3.json': ('R3', _ids('move', 'absorb leechlife megadrain'), ()),
    'r4.json': ('R4', _ids('item', 'blackbelt blackglasses charcoal dragonfang hardstone magnet metalcoat miracleseed '
                                   'mysticwater nevermeltice poisonbarb sharpbeak silverpowder softsand spelltag '
                                   'seaincense apicotberry ganlonberry deepseatooth deepseascale'), ()),
    'w01.json': ('W01', _ids('move', 'glare sing') | _ids('ability', 'soundproof'),
                 ('B00:soundproof', 'B00:sing', 'B00:hypervoice', 'R2:growl', 'R2:metalsound', 'R2:screech',
                  'R2:grasswhistle', 'R2:supersonic')),
}
# The only ids more than one fragment admits (a later batch listing an id an earlier conditional admitted).
SHARED_ADMISSIONS = {
    ('move', 'sing'): {'b00_baseline.json', 'w01.json'},
    ('ability', 'soundproof'): {'b00_baseline.json', 'w01.json'},
    ('ability', 'sturdy'): {'b00_baseline.json', 'm02.json'},
    ('item', 'leppaberry'): {'i1.json', 'rage_leppa.json'},
}


def fragment_admissions(doc):
    out = set()
    for kind in ported.KINDS:
        plural = ported.PLURAL[kind]
        for row in doc.get(plural, []) + doc.get('noop', {}).get(plural, []):
            out.add((kind, row if isinstance(row, str) else row['id']))
    for rule in doc.get('conditional', []):
        out.add((rule['kind'], rule['id']))
    return frozenset(out)


class FragmentDeltaTests(unittest.TestCase):
    """Per-fragment delta: every id each committed fragment admits and every retirement, as literals, so a later
    batch cannot silently admit another batch's members (or retire its rules)."""

    @classmethod
    def setUpClass(cls):
        folder = ROOT / 'gpu_engine' / 'ported'
        cls.docs = {p.name: ported.loads_fragment(p.read_text(encoding='utf-8')) for p in sorted(folder.glob('*.json'))}

    def test_every_committed_fragment_has_a_delta(self):
        self.assertEqual(sorted(self.docs), sorted(FRAGMENT_DELTAS))

    def test_each_fragment_admits_and_retires_exactly_its_literals(self):
        for name, (batch, admits, retires) in FRAGMENT_DELTAS.items():
            with self.subTest(fragment=name):
                doc = self.docs[name]
                self.assertEqual(doc['batch'], batch)
                got = fragment_admissions(doc)
                self.assertEqual(sorted(got - admits), [], 'admitted but not in the literal')
                self.assertEqual(sorted(admits - got), [], 'in the literal but not admitted')
                self.assertEqual(sorted(doc.get('retires', [])), sorted(retires))

    def test_newly_admitted_ids_and_shared_admissions(self):
        owners = {}
        for name, (_, admits, _) in FRAGMENT_DELTAS.items():
            for key in admits:
                owners.setdefault(key, set()).add(name)
        self.assertEqual({key: names for key, names in owners.items() if len(names) > 1}, SHARED_ADMISSIONS)
        # The ids only one fragment admits (its newly admitted members), for the fragments that share any.
        new = {name: admits - set(SHARED_ADMISSIONS) for name, (_, admits, _) in FRAGMENT_DELTAS.items()}
        self.assertEqual(new['w01.json'], _ids('move', 'glare'))
        self.assertEqual(new['m02.json'], _ids('move', 'fissure guillotine horndrill sheercold'))
        self.assertEqual(FRAGMENT_DELTAS['b00_baseline.json'][1] - new['b00_baseline.json'],
                         _ids('move', 'sing') | _ids('ability', 'soundproof sturdy'))

    def test_the_loaded_list_is_exactly_the_union_of_the_deltas(self):
        plist = ported.load()
        union = frozenset().union(*(admits for _, admits, _ in FRAGMENT_DELTAS.values()))
        for kind in ported.KINDS:
            self.assertEqual(plist.admitted(kind), frozenset(i for k, i in union if k == kind), kind)
        retired = {tuple(r.split(':')) for _, _, retires in FRAGMENT_DELTAS.values() for r in retires}
        self.assertEqual(set(plist.retired), retired)
        self.assertEqual(sorted(plist.batches), sorted(batch for batch, _, _ in FRAGMENT_DELTAS.values()))


# Gen 3 batch W03 (five moves; Psywave deferred): the five admitted moves and the two held items refused with them.
W03_MOVES = ('eruption', 'waterspout', 'endeavor', 'superfang', 'falseswipe')
W03_REFUSED_ITEMS = ('focusband', 'kingsrock')


class W03FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m11a.json (WIRE-RULINGS W03 conditions 1, 4 and 5), W03 alone: the five moves are admitted,
    each refused in a pool holding Focus Band or King's Rock (pool-level invalid_with on the MOVE subjects), and an
    unrelated existing pool is unaffected. W03 admitted these five moves only: Psywave is no subject or operand of this
    fragment, and the list without W03b's own fragment (m11a_psywave.json, W03bFragmentTests) still refuses it."""

    @classmethod
    def setUpClass(cls):
        folder = ROOT / 'gpu_engine' / 'ported'
        cls.doc = ported.loads_fragment((folder / 'm11a.json').read_text(encoding='utf-8'))
        cls.plist = _before_w21()
        cls.vocabulary = vocabulary_for(cls.plist, *EXTRA, ('moves', 'psywave'))
        cls.pool = Pool(cls.plist)
        cls.pool.vocabulary = cls.vocabulary

    def m(self, team, slot, **kw):
        return self.pool.member(team, slot, **kw)

    def test_psywave_is_no_subject_or_operand_of_this_fragment(self):
        # W03's historical scope: Psywave is neither listed, nor a conditional subject, nor an operand here.
        named = {row['id'] for row in self.doc['moves']} | {rule['id'] for rule in self.doc['conditional']}
        named |= {i for rule in self.doc['conditional'] for ids in rule['invalid_with'].values() for i in ids}
        named |= set(self.doc['noop']['moves'])
        self.assertNotIn('psywave', named)
        self.assertNotIn(('move', 'psywave'), fragment_admissions(self.doc))

    def test_the_fragment_admits_exactly_the_five_and_retires_nothing(self):
        self.assertEqual(self.doc['batch'], 'W03')
        self.assertEqual(fragment_admissions(self.doc), _ids('move', 'eruption waterspout endeavor superfang falseswipe'))
        self.assertEqual(self.doc.get('retires', []), [])
        self.assertEqual({r['id']: (r['kind'], r['invalid_with']) for r in self.doc['conditional']},
                         {m: ('move', {'items': list(W03_REFUSED_ITEMS)}) for m in W03_MOVES})
        self.assertLessEqual(set(W03_MOVES), self.plist.moves)
        # The notes keep the historical five-member statement (TOP 6 wording).
        for row in self.doc['moves']:
            with self.subTest(move=row['id']):
                self.assertIn('W03 admitted these five moves only; W03b separately owns Psywave and completes M11a.',
                              row['note'])
                self.assertIn('do NOT complete M11a', row['note'])
                self.assertNotIn('stays refused', row['note'])

    def test_each_accepted_move_is_admitted_alone(self):
        for move in W03_MOVES:
            with self.subTest(move=move):
                pool = [self.m(0, 0, moves=(move, 'tackle')), self.m(1, 0, moves=('tackle',), item='leftovers')]
                self.assertEqual(ported.unported(pool, self.vocabulary, ported=self.plist), ())

    def test_each_item_refusal_names_the_move_and_the_item(self):
        for move in W03_MOVES:
            for item in W03_REFUSED_ITEMS:
                with self.subTest(move=move, item=item):
                    # The item on another team of the same pool (pool-level), and on the move's own holder.
                    for pool in ([self.m(0, 0, moves=(move,)), self.m(1, 0, moves=('tackle',), item=item)],
                                 [self.m(0, 0, moves=(move,), item=item)]):
                        found = ported.unported(pool, self.vocabulary, ported=self.plist)
                        self.assertIn(ported.Finding(0, 0, 'move', move, f'W03:{move}:invalid_with:item:{item}'), found)
                        # Both items stay unported on their own as well (I4 is not admitted by W03).
                        self.assertIn(item, {f.id for f in found if f.kind == 'item' and f.rule == 'unported'})

    def test_w03_alone_does_not_admit_psywave(self):
        # W03's historical scope, as a negative control: under the list WITHOUT W03b's fragment (m11a_psywave.json) but
        # with m11a.json, Psywave is refused as unported, alone and next to each W03 move.
        without_w03b = _before_w21(exclude=('m11a_psywave.json',))
        found = ported.unported([self.m(0, 0, moves=('psywave', 'tackle'))], self.vocabulary, ported=without_w03b)
        self.assertEqual(found, (ported.Finding(0, 0, 'move', 'psywave', 'unported'),))
        for move in W03_MOVES:
            with self.subTest(move=move):
                found = ported.unported([self.m(0, 0, moves=(move, 'psywave'))], self.vocabulary, ported=without_w03b)
                self.assertEqual(found, (ported.Finding(0, 0, 'move', 'psywave', 'unported'),))
        # No W03 rule names Psywave in the full list either (its only rule is W03b's).
        self.assertEqual([r for r in self.plist.rules if r.batch == 'W03' and r.id == 'psywave'], [])

    def test_an_unrelated_existing_pool_is_unaffected(self):
        # Ordinary admitted moves and items, including Leftovers and Choice Band, with no W03 move: nothing refused, and
        # the same as under the list without m11a.json.
        pool = [self.m(0, 0, moves=('tackle', 'surf'), item='leftovers'),
                self.m(1, 0, moves=('earthquake', 'fissure'), item='choiceband', ability='intimidate')]
        self.assertEqual(ported.unported(pool, self.vocabulary, ported=self.plist), ())
        without = _before_w21(exclude=('m11a.json',))
        self.assertEqual(ported.unported(pool, self.vocabulary, ported=without), ())
        # m11a.json contributes exactly the five (Psywave stays admitted by W03b's own fragment).
        self.assertEqual(self.plist.moves - without.moves, frozenset(W03_MOVES))
        self.assertEqual((self.plist.abilities, self.plist.items), (without.abilities, without.items))


W21_FILE = 'i4.json'


def _fragments(exclude=()):
    folder = ROOT / 'gpu_engine' / 'ported'
    return [(p.name, ported.loads_fragment(p.read_text(encoding='utf-8')))
            for p in sorted(folder.glob('*.json')) if p.name not in exclude]


def _list_without(name):
    return ported.build(_fragments(exclude=(name,)))


def _before_w21_fragments(exclude=()):
    """Every committed fragment as it stood BEFORE W21: i4.json retires the pure Focus Band / King's Rock conditionals,
    so the pre-W21 batch tests judge the list without it."""
    return _fragments(exclude=(W21_FILE, *exclude))


def _before_w21(exclude=()):
    return ported.build(_before_w21_fragments(exclude=exclude))


# Gen 3 move callers (they execute another move): W03b admits none of them (WIRE-RULINGS W03b condition 1; W25).
CALLER_MOVES = ('assist', 'metronome', 'mirrormove', 'naturepower', 'sleeptalk')


class W03bFragmentTests(unittest.TestCase):
    """gpu_engine/ported/m11a_psywave.json (WIRE-RULINGS "W03b: Psywave", X24), batch W03b in its own fragment: it admits
    exactly Psywave, retires nothing, refuses Focus Band and King's Rock against the psywave MOVE subject under the rule
    ids W03b:psywave:invalid_with:item:<x> (W21 later retires W03b:psywave), admits no caller, and a second fragment
    declaring batch W03b is still refused."""

    FILE = 'm11a_psywave.json'

    @classmethod
    def setUpClass(cls):
        folder = ROOT / 'gpu_engine' / 'ported'
        cls.doc = ported.loads_fragment((folder / cls.FILE).read_text(encoding='utf-8'))
        cls.plist = _before_w21()
        cls.without = _before_w21(exclude=(cls.FILE,))
        cls.vocabulary = vocabulary_for(cls.plist, *EXTRA, ('moves', 'psywave'))
        cls.pool = Pool(cls.plist)
        cls.pool.vocabulary = cls.vocabulary

    def m(self, team, slot, **kw):
        return self.pool.member(team, slot, **kw)

    def test_the_fragment_admits_exactly_psywave_and_retires_nothing(self):
        d = self.doc
        self.assertEqual((d['schema'], d['batch']), (ported.SCHEMA, 'W03b'))
        self.assertIn('W03b', self.plist.batches)
        self.assertEqual(fragment_admissions(d), _ids('move', 'psywave'))
        self.assertEqual([row['id'] for row in d['moves']], ['psywave'])
        self.assertEqual((d['abilities'], d['items']), ([], []))
        self.assertEqual(d['noop'], {'moves': [], 'abilities': [], 'items': []})
        self.assertEqual(d.get('retires', []), [])
        self.assertEqual({r['id']: (r['kind'], r['invalid_with']) for r in d['conditional']},
                         {'psywave': ('move', {'items': list(W03_REFUSED_ITEMS)})})
        # The loaded list differs from the list without this fragment by exactly Psywave and its one rule, and this
        # fragment retires no rule of any batch.
        self.assertEqual(self.plist.moves - self.without.moves, frozenset({'psywave'}))
        self.assertEqual(self.without.moves - self.plist.moves, frozenset())
        self.assertEqual((self.plist.abilities, self.plist.items), (self.without.abilities, self.without.items))
        self.assertEqual(set(self.plist.retired), set(self.without.retired))
        self.assertEqual({(r.batch, r.id) for r in self.plist.rules} - {(r.batch, r.id) for r in self.without.rules},
                         {('W03b', 'psywave')})
        self.assertEqual({(r.batch, r.id) for r in self.without.rules} - {(r.batch, r.id) for r in self.plist.rules},
                         set())

    def test_psywave_is_admitted_alone_and_next_to_an_admitted_move(self):
        alone = ported.unported([self.m(0, 0, moves=('psywave', 'tackle'))], self.vocabulary, ported=self.plist)
        self.assertEqual(alone, ())
        for move in W03_MOVES:
            with self.subTest(move=move):
                found = ported.unported([self.m(0, 0, moves=(move, 'psywave')), self.m(1, 0, moves=(move,))],
                                        self.vocabulary, ported=self.plist)
                self.assertEqual(found, ())

    def test_both_item_restrictions_name_the_move_the_item_and_batch_w03b(self):
        for item in W03_REFUSED_ITEMS:
            with self.subTest(item=item):
                for pool in ([self.m(0, 0, moves=('psywave',)), self.m(1, 0, moves=('tackle',), item=item)],
                             [self.m(0, 0, moves=('psywave',), item=item)]):
                    found = ported.unported(pool, self.vocabulary, ported=self.plist)
                    self.assertIn(ported.Finding(0, 0, 'move', 'psywave', f'W03b:psywave:invalid_with:item:{item}'),
                                  found)
                    self.assertNotIn(ported.Finding(0, 0, 'move', 'psywave', f'W03:psywave:invalid_with:item:{item}'),
                                     found)
                    self.assertIn(item, {f.id for f in found if f.kind == 'item' and f.rule == 'unported'})
        # Control: the same pool with Leftovers instead raises no Psywave finding.
        found = ported.unported([self.m(0, 0, moves=('psywave',)), self.m(1, 0, moves=('tackle',), item='leftovers')],
                                self.vocabulary, ported=self.plist)
        self.assertEqual(found, ())
        # The five W03 restrictions stay in place beside it.
        for move in W03_MOVES:
            with self.subTest(move=move):
                found = ported.unported([self.m(0, 0, moves=(move,), item='focusband')], self.vocabulary,
                                        ported=self.plist)
                self.assertIn(ported.Finding(0, 0, 'move', move, f'W03:{move}:invalid_with:item:focusband'), found)

    def test_psywave_is_refused_under_the_list_without_this_fragment(self):
        found = ported.unported([self.m(0, 0, moves=('psywave', 'tackle'))], self.vocabulary, ported=self.without)
        self.assertEqual(found, (ported.Finding(0, 0, 'move', 'psywave', 'unported'),))

    def test_no_caller_is_admitted(self):
        admitted = fragment_admissions(self.doc)
        named = {i for rule in self.doc['conditional'] for ids in rule['invalid_with'].values() for i in ids}
        for caller in CALLER_MOVES:
            with self.subTest(caller=caller):
                self.assertNotIn(('move', caller), admitted)
                self.assertNotIn(caller, named)
                # Whatever status a caller has comes from other fragments: this fragment does not change it.
                self.assertEqual(caller in self.plist.moves, caller in self.without.moves)

    def test_a_second_w03b_batch_is_refused_and_w21_retires_w03b_psywave(self):
        fragments = _before_w21_fragments()
        # Duplicate-batch refusal still enforced for a second fragment declaring W03b, empty or a copy.
        for extra in (fragment('W03b'), dict(self.doc)):
            with self.subTest(extra=sorted(extra)):
                with self.assertRaisesRegex(ported.PortedFragmentError, "batch 'W03b' is declared by two fragments"):
                    ported.build(fragments + [('zz_second_w03b.json', extra)])
        # A distinct batch name loads (the loader refuses duplicate names, not a new one).
        self.assertIn('W03c', ported.build(fragments + [('zz_w03c.json', fragment('W03c'))]).batches)
        # The rule is retired as W03b:psywave (W21's obligation); a W03:psywave retirement names no conditional.
        retired = ported.build(fragments + [('zz_w21.json', fragment('W21', retires=['W03b:psywave']))])
        self.assertIn(('W03b', 'psywave'), retired.retired)
        self.assertIn('psywave', retired.moves)
        found = ported.unported([self.m(0, 0, moves=('psywave',), item='focusband')], self.vocabulary, ported=retired)
        self.assertNotIn('psywave', {f.id for f in found})
        with self.assertRaisesRegex(ported.PortedFragmentError, r'retires W03:psywave, which names 0 conditionals'):
            ported.build(fragments + [('zz_w21.json', fragment('W21', retires=['W03:psywave']))])


class W13FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m09b.json (WIRE-RULINGS M09b), batch W13: it admits exactly Ingrain, Memento and Nightmare, does
    NOT list Curse (B00 admits it), retires B00:curse (gpu_engine/ported/b00_baseline.json:362-364), and a Ghost-type
    Curse holder (own type, Color Change, Trace, Transform) is admitted under the loaded list but refused without m09b."""

    FILE = 'm09b.json'
    MEMBERS = ('ingrain', 'memento', 'nightmare')

    @classmethod
    def setUpClass(cls):
        folder = ROOT / 'gpu_engine' / 'ported'
        cls.doc = ported.loads_fragment((folder / cls.FILE).read_text(encoding='utf-8'))
        cls.plist = _before_w21()
        cls.without = _before_w21(exclude=(cls.FILE,))
        cls.vocabulary = vocabulary_for(cls.plist, *EXTRA, ('abilities', 'colorchange'))
        cls.pool = Pool(cls.plist)
        cls.pool.vocabulary = cls.vocabulary

    def m(self, team, slot, **kw):
        return self.pool.member(team, slot, **kw)

    def test_the_fragment_admits_exactly_the_three_and_retires_b00_curse(self):
        d = self.doc
        self.assertEqual((d['schema'], d['batch']), (ported.SCHEMA, 'W13'))
        self.assertEqual(fragment_admissions(d), _ids('move', 'ingrain memento nightmare'))
        self.assertEqual([row['id'] for row in d['moves']], list(self.MEMBERS))
        self.assertEqual((d['abilities'], d['items'], d['conditional']), ([], [], []))
        self.assertEqual(d['noop'], {'moves': [], 'abilities': [], 'items': []})
        self.assertEqual(d['retires'], ['B00:curse'])
        self.assertEqual(self.plist.moves - self.without.moves, frozenset(self.MEMBERS))
        self.assertIn(('B00', 'curse'), self.plist.retired)
        self.assertNotIn(('B00', 'curse'), self.without.retired)

    def test_curse_is_not_listed_by_the_fragment(self):
        # Mutation negative "fragment admitting curse in moves": listing curse would make it a shared admission with B00.
        named = {row['id'] for row in self.doc['moves']} | set(self.doc['noop']['moves'])
        self.assertNotIn('curse', named)
        self.assertNotIn(('move', 'curse'), fragment_admissions(self.doc))
        self.assertIn('curse', self.plist.moves)   # still admitted, by B00's own conditional

    def test_ghost_curse_holders_are_admitted_only_with_this_fragment(self):
        holders = (dict(species='gengar', types=('ghost',), moves=('curse',)),
                   dict(species='kecleon', moves=('curse',), ability='colorchange'),
                   dict(species='ditto', moves=('curse', 'transform')))
        for kw in holders:
            with self.subTest(holder=kw):
                self.assertEqual(ported.unported([self.m(0, 0, **kw)], self.vocabulary, ported=self.plist), ())
                found = ported.unported([self.m(0, 0, **kw)], self.vocabulary, ported=self.without)
                self.assertTrue(any(f.id == 'curse' and f.rule.startswith('B00:curse:invalid_if_holder') for f in found))

    def test_each_member_is_admitted_and_refused_without_the_fragment(self):
        for move in self.MEMBERS:
            with self.subTest(move=move):
                self.assertEqual(ported.unported([self.m(0, 0, moves=(move, 'tackle'))], self.vocabulary,
                                                 ported=self.plist), ())
                self.assertEqual(ported.unported([self.m(0, 0, moves=(move, 'tackle'))], self.vocabulary,
                                                 ported=self.without),
                                 (ported.Finding(0, 0, 'move', move, 'unported'),))


# Gen 3 batch W15 (M11c): the three admitted moves; Focus Band and King's Rock refused against each MOVE subject (I4).
W15_MOVES = ('magnitude', 'present', 'triattack')
W15_REFUSED_ITEMS = ('focusband', 'kingsrock')


class W15FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m11c.json (WIRE-RULINGS M11c, X24; TASK W15), batch W15 in its own fragment: it admits exactly
    Magnitude, Present and Tri Attack, retires nothing, refuses Focus Band and King's Rock against each of the three MOVE
    subjects under the rule ids W15:<move>:invalid_with:item:<x> (W21 later retires them), admits no caller and no Dig
    (Magnitude's hit on a Dig user is W07's), and leaves an unrelated pool unchanged."""

    FILE = 'm11c.json'

    @classmethod
    def setUpClass(cls):
        folder = ROOT / 'gpu_engine' / 'ported'
        cls.doc = ported.loads_fragment((folder / cls.FILE).read_text(encoding='utf-8'))
        cls.plist = _before_w21()
        cls.without = _before_w21(exclude=(cls.FILE,))
        cls.vocabulary = vocabulary_for(cls.plist, *EXTRA, ('moves', 'dig'))
        cls.pool = Pool(cls.plist)
        cls.pool.vocabulary = cls.vocabulary

    def m(self, team, slot, **kw):
        return self.pool.member(team, slot, **kw)

    def test_the_fragment_admits_exactly_the_three_and_retires_nothing(self):
        d = self.doc
        self.assertEqual((d['schema'], d['batch']), (ported.SCHEMA, 'W15'))
        self.assertIn('W15', self.plist.batches)
        # X24: the literal delta, no other admission, no retirement.
        self.assertEqual(fragment_admissions(d), _ids('move', 'magnitude present triattack'))
        self.assertEqual([row['id'] for row in d['moves']], list(W15_MOVES))
        self.assertEqual({row['id']: row['source'] for row in d['moves']},
                         {'magnitude': 'data/moves.ts:10897', 'present': 'data/moves.ts:13924',
                          'triattack': 'data/moves.ts:19852'})
        self.assertEqual((d['abilities'], d['items']), ([], []))
        self.assertEqual(d['noop'], {'moves': [], 'abilities': [], 'items': []})
        self.assertEqual(d.get('retires', []), [])
        self.assertEqual({r['id']: (r['kind'], r['invalid_with']) for r in d['conditional']},
                         {m: ('move', {'items': list(W15_REFUSED_ITEMS)}) for m in W15_MOVES})
        self.assertEqual(self.plist.moves - self.without.moves, frozenset(W15_MOVES))
        self.assertEqual(self.without.moves - self.plist.moves, frozenset())
        self.assertEqual((self.plist.abilities, self.plist.items), (self.without.abilities, self.without.items))
        self.assertEqual(set(self.plist.retired), set(self.without.retired))
        self.assertEqual({(r.batch, r.id) for r in self.plist.rules} - {(r.batch, r.id) for r in self.without.rules},
                         {('W15', m) for m in W15_MOVES})

    def test_king_rocks_gen3_list_names_magnitude_only(self):
        """data/mods/gen3/items.ts:142 names magnitude, not present or triattack: the fragment cites that line for
        Magnitude and refuses the other two as the conservative common restriction (reason text)."""
        reasons = {r['id']: (r['source'], r['reason']) for r in self.doc['conditional']}
        self.assertEqual(reasons['magnitude'][0], 'data/mods/gen3/items.ts:142')
        self.assertIn('names magnitude', reasons['magnitude'][1])
        for move in ('present', 'triattack'):
            with self.subTest(move=move):
                self.assertIn(f'does not name {move}', reasons[move][1])
                self.assertIn('conservative common restriction', reasons[move][1])

    def test_each_move_is_admitted_alone_and_together(self):
        for move in W15_MOVES:
            with self.subTest(move=move):
                pool = [self.m(0, 0, moves=(move, 'tackle')), self.m(1, 0, moves=('tackle',), item='leftovers')]
                self.assertEqual(ported.unported(pool, self.vocabulary, ported=self.plist), ())
        self.assertEqual(ported.unported([self.m(0, 0, moves=W15_MOVES)], self.vocabulary, ported=self.plist), ())

    def test_each_item_refusal_names_the_move_the_item_and_batch_w15(self):
        """Mutation negative (TASK W15): a fragment omitting the kingsrock refusal on one subject fails here."""
        for move in W15_MOVES:
            for item in W15_REFUSED_ITEMS:
                with self.subTest(move=move, item=item):
                    for pool in ([self.m(0, 0, moves=(move,)), self.m(1, 0, moves=('tackle',), item=item)],
                                 [self.m(0, 0, moves=(move,), item=item)]):
                        found = ported.unported(pool, self.vocabulary, ported=self.plist)
                        self.assertIn(ported.Finding(0, 0, 'move', move, f'W15:{move}:invalid_with:item:{item}'), found)
                        self.assertIn(item, {f.id for f in found if f.kind == 'item' and f.rule == 'unported'})
        # Control: Leftovers raises no W15 finding.
        found = ported.unported([self.m(0, 0, moves=W15_MOVES), self.m(1, 0, moves=('tackle',), item='leftovers')],
                                self.vocabulary, ported=self.plist)
        self.assertEqual(found, ())

    def test_the_moves_are_refused_under_the_list_without_this_fragment(self):
        for move in W15_MOVES:
            with self.subTest(move=move):
                found = ported.unported([self.m(0, 0, moves=(move, 'tackle'))], self.vocabulary, ported=self.without)
                self.assertEqual(found, (ported.Finding(0, 0, 'move', move, 'unported'),))

    def test_dig_is_not_admitted(self):
        """Magnitude's hit on a Dig user (and its x2) is unreachable here: Dig stays unported until W07
        (WIRE-RULINGS M04 / W07), so no pool can hold both.

        CHANGED EXPECTATION (Gen 3 batch W07): W07's own fragment gpu_engine/ported/m04.json admits Dig and wires
        Magnitude's hit through it (two_turn.HIT_THROUGH / FINAL_DOUBLE). W15's claim is the list WITHOUT W07's
        fragment (every other committed fragment, W15's included), asserted unchanged there; the W07 half (Dig admitted,
        Magnitude + Dig admitted together) is asserted beside it."""
        before_w07 = _list_without('m04.json')
        self.assertIn('magnitude', before_w07.moves)
        self.assertNotIn('dig', before_w07.moves)
        found = ported.unported([self.m(0, 0, moves=('magnitude',)), self.m(1, 0, moves=('dig',))], self.vocabulary,
                                ported=before_w07)
        self.assertIn(ported.Finding(1, 0, 'move', 'dig', 'unported'), found)
        self.assertNotIn('magnitude', {f.id for f in found})
        # W07: the full list admits Dig, and the same pool raises no finding.
        self.assertIn('dig', self.plist.moves)
        self.assertEqual(ported.unported([self.m(0, 0, moves=('magnitude',)), self.m(1, 0, moves=('dig',))],
                                         self.vocabulary, ported=self.plist), ())

    def test_no_caller_is_admitted(self):
        admitted = fragment_admissions(self.doc)
        named = {i for rule in self.doc['conditional'] for ids in rule['invalid_with'].values() for i in ids}
        for caller in CALLER_MOVES:
            with self.subTest(caller=caller):
                self.assertNotIn(('move', caller), admitted)
                self.assertNotIn(caller, named)
                self.assertEqual(caller in self.plist.moves, caller in self.without.moves)

    def test_an_unrelated_existing_pool_is_unaffected(self):
        pool = [self.m(0, 0, moves=('tackle', 'surf'), item='leftovers'),
                self.m(1, 0, moves=('earthquake', 'fissure'), item='choiceband', ability='intimidate')]
        self.assertEqual(ported.unported(pool, self.vocabulary, ported=self.plist), ())
        self.assertEqual(ported.unported(pool, self.vocabulary, ported=self.without), ())

    def test_a_second_w15_batch_is_refused_and_w21_retires_each_rule(self):
        fragments = _before_w21_fragments()
        with self.assertRaisesRegex(ported.PortedFragmentError, "batch 'W15' is declared by two fragments"):
            ported.build(fragments + [('zz_second_w15.json', fragment('W15'))])
        retired = ported.build(fragments + [('zz_w21.json', fragment('W21', retires=[f'W15:{m}' for m in W15_MOVES]))])
        for move in W15_MOVES:
            with self.subTest(move=move):
                self.assertIn(('W15', move), retired.retired)
                found = ported.unported([self.m(0, 0, moves=(move,), item='kingsrock')], self.vocabulary, ported=retired)
                self.assertNotIn(move, {f.id for f in found})


# Gen 3 batch W05 (M01): the fifteen admitted moves (fourteen multihit members plus Double Kick) and the two held items
# refused with each of them until I4 (W21).
W05_MOVES = ('armthrust', 'barrage', 'bonerush', 'bulletseed', 'cometpunch', 'doublekick', 'doubleslap', 'furyattack',
             'furyswipes', 'iciclespear', 'pinmissile', 'rockblast', 'spikecannon', 'triplekick', 'twineedle')
W05_REFUSED_ITEMS = ('focusband', 'kingsrock')
# The proof families the fifteen m01.json rows name (gpu_engine/ported/m01.json `family`). At the wave-2 integration on K
# (VERDICT-W05-DESIGN section 5) these six carry the repository's actual "TODAY" status with no waiting batch
# (gpu_engine/proof_families.json), not a new "ported" status.
W05_FAMILIES = ('D03a', 'D03b', 'D03c', 'D04b', 'SG-triplekick', 'SG-twineedle')


def _proof_family_rows(node, out=None):
    """Every (name, row) in gpu_engine/proof_families.json whose row carries both `status` and `wire_batch`."""
    out = {} if out is None else out
    if isinstance(node, dict):
        for name, value in node.items():
            if isinstance(value, dict) and 'status' in value and 'wire_batch' in value:
                out.setdefault(name, []).append(value)
            _proof_family_rows(value, out)
    elif isinstance(node, list):
        for value in node:
            _proof_family_rows(value, out)
    return out


class W05FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m01.json (WIRE-RULINGS M01), batch W05: it admits exactly the fifteen moves, retires nothing,
    refuses Focus Band and King's Rock against each MOVE subject under W05:<move>:invalid_with:item:<x> (W21 retires
    them), does not touch Bonemerang (B00's), and the list without it refuses every member.

    Wave-2 integration on K (VERDICT-W05-DESIGN section 5): the fifteen conditional admissions are integrated WITHOUT
    promoting the deferred item behaviours (Focus Band and King's Rock stay unported, every W05 rule stays active), and
    the six proof families the rows name carry the actual TODAY status with no waiting batch."""

    FILE = 'm01.json'

    @classmethod
    def setUpClass(cls):
        folder = ROOT / 'gpu_engine' / 'ported'
        cls.doc = ported.loads_fragment((folder / cls.FILE).read_text(encoding='utf-8'))
        cls.plist = _before_w21()
        cls.without = _before_w21(exclude=(cls.FILE,))
        cls.vocabulary = vocabulary_for(cls.plist, *EXTRA)
        cls.pool = Pool(cls.plist)
        cls.pool.vocabulary = cls.vocabulary

    def m(self, team, slot, **kw):
        return self.pool.member(team, slot, **kw)

    def test_the_fragment_admits_exactly_the_fifteen_and_retires_nothing(self):
        d = self.doc
        self.assertEqual((d['schema'], d['batch']), (ported.SCHEMA, 'W05'))
        self.assertEqual(fragment_admissions(d), _ids('move', W05_MOVES))
        self.assertEqual(sorted(row['id'] for row in d['moves']), sorted(W05_MOVES))
        self.assertEqual((d['abilities'], d['items']), ([], []))
        self.assertEqual(d['noop'], {'moves': [], 'abilities': [], 'items': []})
        self.assertEqual(d.get('retires', []), [])
        self.assertEqual({r['id']: (r['kind'], r['invalid_with']) for r in d['conditional']},
                         {move: ('move', {'items': list(W05_REFUSED_ITEMS)}) for move in W05_MOVES})
        for rule in d['conditional']:
            with self.subTest(move=rule['id']):
                self.assertIn('W21', rule['reason'])
                self.assertIn(f"W05:{rule['id']}", rule['reason'])
        self.assertEqual(self.plist.moves - self.without.moves, frozenset(W05_MOVES))
        self.assertEqual(self.without.moves - self.plist.moves, frozenset())
        self.assertEqual(set(self.plist.retired), set(self.without.retired))
        self.assertNotIn(('move', 'bonemerang'), fragment_admissions(d))
        self.assertIn('bonemerang', self.without.moves)
        # Integrated on K without promoting the deferred item behaviours: no item or ability is admitted by this
        # fragment, both refused items stay unported, and every one of the fifteen W05 rules is active (none retired).
        self.assertEqual((self.plist.abilities, self.plist.items), (self.without.abilities, self.without.items))
        for item in W05_REFUSED_ITEMS:
            self.assertNotIn(item, self.plist.items)
        self.assertEqual({(r.batch, r.id) for r in self.plist.rules} - {(r.batch, r.id) for r in self.without.rules},
                         {('W05', move) for move in W05_MOVES})
        self.assertFalse({('W05', move) for move in W05_MOVES} & set(self.plist.retired))

    def test_each_member_is_admitted_and_refused_under_the_list_without_this_fragment(self):
        for move in W05_MOVES:
            with self.subTest(move=move):
                pool = [self.m(0, 0, moves=(move, 'tackle'))]
                self.assertEqual(ported.unported(pool, self.vocabulary, ported=self.plist), ())
                self.assertEqual(ported.unported(pool, self.vocabulary, ported=self.without),
                                 (ported.Finding(0, 0, 'move', move, 'unported'),))

    def test_both_item_restrictions_name_the_move_the_item_and_batch_w05(self):
        for move in W05_MOVES:
            for item in W05_REFUSED_ITEMS:
                with self.subTest(move=move, item=item):
                    for pool in ([self.m(0, 0, moves=(move,)), self.m(1, 0, moves=('tackle',), item=item)],
                                 [self.m(0, 0, moves=(move,), item=item)]):
                        found = ported.unported(pool, self.vocabulary, ported=self.plist)
                        self.assertIn(ported.Finding(0, 0, 'move', move, f'W05:{move}:invalid_with:item:{item}'), found)
        # Negative control: the same pools with Leftovers raise no member finding.
        for move in W05_MOVES:
            with self.subTest(move=move, item='leftovers'):
                found = ported.unported([self.m(0, 0, moves=(move,)), self.m(1, 0, moves=('tackle',), item='leftovers')],
                                        self.vocabulary, ported=self.plist)
                self.assertEqual(found, ())

    def test_a_fragment_without_the_focus_band_refusal_admits_a_focus_band_pool(self):
        """Mutation control (fragment omitting Focus Band): the same fragment with Focus Band dropped from every rule no
        longer refuses a member next to Focus Band, so the literal rule above is what refuses it."""
        mutated = json.loads(json.dumps(self.doc))
        for rule in mutated['conditional']:
            rule['invalid_with'] = {'items': ['kingsrock']}
        fragments = [(name, doc) for name, doc in _fragments() if name != self.FILE] + [(self.FILE, mutated)]
        weakened = ported.build(fragments)
        pool = [self.m(0, 0, moves=('furyswipes',)), self.m(1, 0, moves=('tackle',), item='focusband')]
        rule = ported.Finding(0, 0, 'move', 'furyswipes', 'W05:furyswipes:invalid_with:item:focusband')
        self.assertIn(rule, ported.unported(pool, self.vocabulary, ported=self.plist))
        self.assertNotIn(rule, ported.unported(pool, self.vocabulary, ported=weakened))

    def test_the_six_families_are_today_with_no_waiting_batch(self):
        """Wave-2 integration (VERDICT-W05-DESIGN section 5): the families the fifteen rows name are exactly the six W05
        families, and each carries the repository's actual TODAY status with wire_batch null in
        gpu_engine/proof_families.json; Bonemerang's family keeps its separate W05 conditional re-proof obligation."""
        self.assertEqual({row['family'] for row in self.doc['moves']}, set(W05_FAMILIES))
        families = _proof_family_rows(json.loads((ROOT / 'gpu_engine' / 'proof_families.json').read_text(encoding='utf-8')))
        for name in W05_FAMILIES:
            with self.subTest(family=name):
                self.assertEqual(len(families.get(name, ())), 1, name)
                row = families[name][0]
                self.assertEqual((row['status'], row['wire_batch']), ('TODAY', None))
        self.assertFalse(any(row['wire_batch'] == 'W05' for rows in families.values() for row in rows))
        reproofs = [obligation for row in families.get('D04a', ()) for obligation in
                    row.get('spec', {}).get('conditional_reproofs', ())]
        self.assertIn('W05', [obligation.get('wire_batch') for obligation in reproofs])


# Gen 3 batch W08 (M07): the two delayed-attack moves and the two held items refused with each.
W08_MOVES = ('doomdesire', 'futuresight')


class W08FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m07.json, batch W08: it admits exactly Future Sight and Doom Desire, retires nothing, refuses
    Focus Band (the impact's roll, held_extra column 12, is not allocated before W21) and King's Rock against each MOVE
    subject under W08:<move>:invalid_with:item:<x>, and W21 can retire W08:futuresight / W08:doomdesire."""

    FILE = 'm07.json'

    @classmethod
    def setUpClass(cls):
        folder = ROOT / 'gpu_engine' / 'ported'
        cls.doc = ported.loads_fragment((folder / cls.FILE).read_text(encoding='utf-8'))
        cls.plist = _before_w21()
        cls.without = _before_w21(exclude=(cls.FILE,))
        cls.vocabulary = vocabulary_for(cls.plist, *EXTRA)
        cls.pool = Pool(cls.plist)
        cls.pool.vocabulary = cls.vocabulary

    def m(self, team, slot, **kw):
        return self.pool.member(team, slot, **kw)

    def test_the_fragment_admits_exactly_the_two_moves_and_retires_nothing(self):
        d = self.doc
        self.assertEqual((d['schema'], d['batch']), (ported.SCHEMA, 'W08'))
        self.assertEqual(fragment_admissions(d), _ids('move', W08_MOVES))
        self.assertEqual([row['id'] for row in d['moves']], list(W08_MOVES))
        self.assertEqual((d['abilities'], d['items'], d.get('retires', [])), ([], [], []))
        self.assertEqual({r['id']: (r['kind'], r['invalid_with']) for r in d['conditional']},
                         {move: ('move', {'items': list(W03_REFUSED_ITEMS)}) for move in W08_MOVES})
        self.assertEqual(self.plist.moves - self.without.moves, frozenset(W08_MOVES))
        self.assertEqual((self.plist.abilities, self.plist.items), (self.without.abilities, self.without.items))
        self.assertEqual(set(self.plist.retired), set(self.without.retired))
        self.assertEqual({(r.batch, r.id) for r in self.plist.rules} - {(r.batch, r.id) for r in self.without.rules},
                         {('W08', move) for move in W08_MOVES})

    def test_each_move_is_admitted_and_refused_with_either_item(self):
        for move in W08_MOVES:
            with self.subTest(move=move):
                self.assertEqual(ported.unported([self.m(0, 0, moves=(move, 'tackle'))], self.vocabulary,
                                                 ported=self.plist), ())
                for item in W03_REFUSED_ITEMS:
                    for pool in ([self.m(0, 0, moves=(move,)), self.m(1, 0, moves=('tackle',), item=item)],
                                 [self.m(0, 0, moves=(move,), item=item)]):
                        found = ported.unported(pool, self.vocabulary, ported=self.plist)
                        self.assertIn(ported.Finding(0, 0, 'move', move, f'W08:{move}:invalid_with:item:{item}'), found)
                found = ported.unported([self.m(0, 0, moves=(move,)), self.m(1, 0, moves=('tackle',), item='leftovers')],
                                        self.vocabulary, ported=self.plist)
                self.assertEqual(found, ())
                found = ported.unported([self.m(0, 0, moves=(move,))], self.vocabulary, ported=self.without)
                self.assertEqual(found, (ported.Finding(0, 0, 'move', move, 'unported'),))

    def test_w21_retires_the_w08_rules(self):
        fragments = _before_w21_fragments()
        retired = ported.build(fragments + [('zz_w21.json', fragment('W21', retires=[f'W08:{m}' for m in W08_MOVES]))])
        for move in W08_MOVES:
            self.assertIn(('W08', move), retired.retired)
            found = ported.unported([self.m(0, 0, moves=(move,), item='focusband')], self.vocabulary, ported=retired)
            self.assertNotIn(move, {f.id for f in found})


# Gen 3 batch W12 (M11b): the six gated moves; each refused beside Focus Band or King's Rock. King's Rock's Gen 3 list
# (data/mods/gen3/items.ts:142) names snore, revenge and weatherball, and not dreameater, fakeout or smellingsalts.
W12_MOVES = ('dreameater', 'fakeout', 'revenge', 'smellingsalts', 'snore', 'weatherball')
W12_KINGS_ROCK_LISTED = frozenset({'snore', 'revenge', 'weatherball'})


class W12FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m11b.json (WIRE-RULINGS M11b, X24), batch W12 in its own fragment: it admits exactly the six,
    retires nothing, and refuses Focus Band and King's Rock against each MOVE subject under W12:<move>:invalid_with:item:<x>.
    Mutation negative: the fragment omitting the King's Rock refusal on snore fails test_kings_rock_on_snore_is_refused."""

    FILE = 'm11b.json'

    @classmethod
    def setUpClass(cls):
        folder = ROOT / 'gpu_engine' / 'ported'
        cls.doc = ported.loads_fragment((folder / cls.FILE).read_text(encoding='utf-8'))
        cls.plist = _before_w21()
        cls.without = _before_w21(exclude=(cls.FILE,))
        cls.vocabulary = vocabulary_for(cls.plist, *EXTRA)
        cls.pool = Pool(cls.plist)
        cls.pool.vocabulary = cls.vocabulary

    def m(self, team, slot, **kw):
        return self.pool.member(team, slot, **kw)

    def test_the_fragment_admits_exactly_the_six_and_retires_nothing(self):
        d = self.doc
        self.assertEqual((d['schema'], d['batch']), (ported.SCHEMA, 'W12'))
        self.assertEqual(fragment_admissions(d), _ids('move', W12_MOVES))
        self.assertEqual(sorted(row['id'] for row in d['moves']), sorted(W12_MOVES))
        self.assertEqual((d['abilities'], d['items']), ([], []))
        self.assertEqual(d['noop'], {'moves': [], 'abilities': [], 'items': []})
        self.assertEqual(d.get('retires', []), [])
        self.assertEqual({r['id']: (r['kind'], r['invalid_with']) for r in d['conditional']},
                         {m: ('move', {'items': ['focusband', 'kingsrock']}) for m in W12_MOVES})
        self.assertEqual(self.plist.moves - self.without.moves, frozenset(W12_MOVES))
        self.assertEqual(self.without.moves - self.plist.moves, frozenset())
        self.assertEqual(set(self.plist.retired), set(self.without.retired))
        self.assertEqual({(r.batch, r.id) for r in self.plist.rules} - {(r.batch, r.id) for r in self.without.rules},
                         {('W12', m) for m in W12_MOVES})

    def test_the_ids_are_the_gated_module_ids(self):
        from gpu_engine import gated_moves as g
        self.assertEqual(set(W12_MOVES), {g.DREAM_EATER, g.FAKE_OUT, g.REVENGE, g.SMELLING_SALTS, g.SNORE, g.WEATHER_BALL})

    def test_each_move_is_admitted_alone(self):
        for move in W12_MOVES:
            with self.subTest(move=move):
                pool = [self.m(0, 0, moves=(move, 'tackle')), self.m(1, 0, moves=('tackle',), item='leftovers')]
                self.assertEqual(ported.unported(pool, self.vocabulary, ported=self.plist), ())
                found = ported.unported(pool, self.vocabulary, ported=self.without)
                self.assertIn(ported.Finding(0, 0, 'move', move, 'unported'), found)

    def test_each_item_refusal_names_the_move_and_the_item(self):
        for move in W12_MOVES:
            for item in ('focusband', 'kingsrock'):
                with self.subTest(move=move, item=item):
                    for pool in ([self.m(0, 0, moves=(move,)), self.m(1, 0, moves=('tackle',), item=item)],
                                 [self.m(0, 0, moves=(move,), item=item)]):
                        found = ported.unported(pool, self.vocabulary, ported=self.plist)
                        self.assertIn(ported.Finding(0, 0, 'move', move, f'W12:{move}:invalid_with:item:{item}'), found)

    def test_kings_rock_on_snore_is_refused(self):
        """M11b.R4: King's Rock adds its own 10% flinch secondary to Snore (data/mods/gen3/items.ts:142); not wired before
        W21, so the pool is refused."""
        found = ported.unported([self.m(0, 0, moves=('snore',)), self.m(1, 0, moves=('tackle',), item='kingsrock')],
                                self.vocabulary, ported=self.plist)
        self.assertIn(ported.Finding(0, 0, 'move', 'snore', 'W12:snore:invalid_with:item:kingsrock'), found)
        rule = next(r for r in self.doc['conditional'] if r['id'] == 'snore')
        self.assertIn('kingsrock', rule['invalid_with']['items'])
        for row in self.doc['conditional']:
            with self.subTest(move=row['id']):
                listed = row['id'] in W12_KINGS_ROCK_LISTED
                self.assertEqual('NOT on King' not in row['reason'], listed)

    def test_an_unrelated_existing_pool_is_unaffected(self):
        pool = [self.m(0, 0, moves=('tackle', 'surf'), item='leftovers'),
                self.m(1, 0, moves=('earthquake', 'fissure'), item='choiceband', ability='intimidate')]
        self.assertEqual(ported.unported(pool, self.vocabulary, ported=self.plist), ())
        self.assertEqual(ported.unported(pool, self.vocabulary, ported=self.without), ())


# Gen 3 batch W04 (M05): the four admitted setters, the retired B00 rule, and every pool-level refusal, literal.
W04_MOVES = ('reflect', 'lightscreen', 'mist', 'safeguard')
W04_CALLERS = ('magiccoat', 'metronome', 'sleeptalk', 'snatch')
# The refusals gpu_engine/ported/m05.json carries now (m05.json:19, :22, :25, :28): after W04b each setter keeps only the
# caller / stealer restriction (W25 retires the callers, W27 Snatch and Magic Coat).
W04_REFUSALS = {move: {'moves': list(W04_CALLERS)} for move in W04_MOVES}
# The W04 refusals as committed before W04b (the operands W04b's replacement rules dropped, plus the callers).
W04_HISTORICAL_REFUSALS = {
    'reflect': {'moves': list(W04_CALLERS)},
    'lightscreen': {'moves': ['magiccoat', 'metronome', 'pursuit', 'sleeptalk', 'snatch']},
    'mist': {'moves': ['acid', 'aurorabeam', 'bubble', 'bubblebeam', 'constrict', 'crunch', 'crushclaw', 'icywind', 'irontail',
                       'lusterpurge', 'magiccoat', 'metronome', 'mistball', 'mudshot', 'mudslap', 'muddywater', 'octazooka',
                       'psychic', 'rocksmash', 'rocktomb', 'shadowball', 'sleeptalk', 'snatch'],
             'abilities': ['intimidate']},
    'safeguard': {'moves': ['blazekick', 'blizzard', 'bodyslam', 'confusion', 'dizzypunch', 'dragonbreath', 'dynamicpunch',
                            'ember', 'fireblast', 'firepunch', 'flamethrower', 'flamewheel', 'heatwave', 'icebeam', 'icepunch',
                            'lick', 'magiccoat', 'metronome', 'poisonfang', 'poisonsting', 'poisontail', 'powdersnow', 'psybeam',
                            'sacredfire', 'secretpower', 'signalbeam', 'sleeptalk', 'sludge', 'sludgebomb', 'smog', 'snatch',
                            'spark', 'thunder', 'thunderbolt', 'thunderpunch', 'thundershock', 'waterpulse', 'zapcannon'],
                  'abilities': ['effectspore', 'flamebody', 'poisonpoint', 'static', 'synchronize']},
}
# Every operand W04b retired, by literal name (W04_HISTORICAL_REFUSALS minus the committed rule; the W04b report's
# "Dropped operands": Light Screen pursuit; Mist the secondary-drop moves and Intimidate; Safeguard the secondary
# status / confusion moves and the five contact / Synchronize abilities). Reflect retired nothing.
W04_RETIRED = {
    'reflect': {},
    'lightscreen': {'moves': ['pursuit']},
    'mist': {'moves': ['acid', 'aurorabeam', 'bubble', 'bubblebeam', 'constrict', 'crunch', 'crushclaw', 'icywind', 'irontail',
                       'lusterpurge', 'mistball', 'muddywater', 'mudshot', 'mudslap', 'octazooka', 'psychic', 'rocksmash',
                       'rocktomb', 'shadowball'],
             'abilities': ['intimidate']},
    'safeguard': {'moves': ['blazekick', 'blizzard', 'bodyslam', 'confusion', 'dizzypunch', 'dragonbreath', 'dynamicpunch',
                            'ember', 'fireblast', 'firepunch', 'flamethrower', 'flamewheel', 'heatwave', 'icebeam', 'icepunch',
                            'lick', 'poisonfang', 'poisonsting', 'poisontail', 'powdersnow', 'psybeam', 'sacredfire',
                            'secretpower', 'signalbeam', 'sludge', 'sludgebomb', 'smog', 'spark', 'thunder', 'thunderbolt',
                            'thunderpunch', 'thundershock', 'waterpulse', 'zapcannon'],
                  'abilities': ['effectspore', 'flamebody', 'poisonpoint', 'static', 'synchronize']},
}


class W04FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m05.json: Reflect, Light Screen, Mist and Safeguard are admitted; B00's Brick Break conditional
    is retired (Brick Break next to a screen is admitted, and still refused under the list without m05.json); each
    pool-level refusal m05.json still carries (the caller / stealer restrictions W25 / W27 retire) names its subject and
    operand; each operand W04b retired is admitted next to its setter now and refused under the pre-W04b rules; an
    unrelated existing pool is unaffected."""

    @classmethod
    def setUpClass(cls):
        folder = ROOT / 'gpu_engine' / 'ported'
        cls.doc = ported.loads_fragment((folder / 'm05.json').read_text(encoding='utf-8'))
        cls.plist = ported.load()
        cls.without = ported.build([(p.name, ported.loads_fragment(p.read_text(encoding='utf-8')))
                                    for p in sorted(folder.glob('*.json')) if p.name != 'm05.json'])
        # The same fragments with m05.json's conditionals restored to their pre-W04b operands (the refused-before control).
        historical = []
        for p in sorted(folder.glob('*.json')):
            doc = ported.loads_fragment(p.read_text(encoding='utf-8'))
            if p.name == 'm05.json':
                for rule in doc['conditional']:
                    rule['invalid_with'] = json.loads(json.dumps(W04_HISTORICAL_REFUSALS[rule['id']]))
            historical.append((p.name, doc))
        cls.historical = ported.build(historical)
        # The retired operands are no longer referenced by the list, so they are added to the vocabulary explicitly.
        retired = [(key, name) for operands in W04_RETIRED.values() for key, names in operands.items() for name in names]
        cls.vocabulary = vocabulary_for(cls.plist, *EXTRA, *retired)
        cls.pool = Pool(cls.plist)
        cls.pool.vocabulary = cls.vocabulary

    def m(self, team, slot, **kw):
        return self.pool.member(team, slot, **kw)

    def found(self, *members, plist=None):
        return ported.unported(members, self.vocabulary, ported=self.plist if plist is None else plist)

    def test_the_fragment_admits_exactly_the_four_and_retires_brick_break(self):
        self.assertEqual(self.doc['batch'], 'W04')
        self.assertEqual(fragment_admissions(self.doc), _ids('move', 'reflect lightscreen mist safeguard'))
        self.assertEqual(self.doc['retires'], ['B00:brickbreak'])
        self.assertEqual({r['id']: (r['kind'], r['invalid_with']) for r in self.doc['conditional']},
                         {move: ('move', W04_REFUSALS[move]) for move in W04_MOVES})
        self.assertLessEqual(set(W04_MOVES), self.plist.moves)
        self.assertIn(('B00', 'brickbreak'), self.plist.retired)
        self.assertIn('brickbreak', self.plist.moves)
        # W04b replaced the conditionals in place (ported.py retires whole conditionals only): each W04 rule is active,
        # none is retired, and the three replaced rules say so (m05.json:23, :26, :29); Reflect's is unchanged (:20).
        active = {(r.batch, r.id): r for r in self.plist.rules}
        for move in W04_MOVES:
            self.assertEqual(active[('W04', move)].invalid_with, (('move', frozenset(W04_CALLERS)),))
            self.assertNotIn(('W04', move), self.plist.retired)
        reasons = {r['id']: r['reason'] for r in self.doc['conditional']}
        self.assertEqual({m for m in W04_MOVES if reasons[m].startswith('W04b REPLACEMENT RULE')},
                         {'lightscreen', 'mist', 'safeguard'})
        # The retirements, as an exact literal list per setter and operand kind: the pre-W04b operands minus the
        # committed rule is exactly W04_RETIRED (no more, no fewer), and no caller was retired.
        for move in W04_MOVES:
            with self.subTest(move=move):
                kinds = set(W04_HISTORICAL_REFUSALS[move]) | set(W04_REFUSALS[move])
                dropped = {k: sorted(set(W04_HISTORICAL_REFUSALS[move].get(k, ())) - set(W04_REFUSALS[move].get(k, ())))
                           for k in kinds}
                self.assertEqual({k: v for k, v in dropped.items() if v}, W04_RETIRED[move])
                for k in kinds:
                    self.assertLessEqual(set(W04_REFUSALS[move].get(k, ())), set(W04_HISTORICAL_REFUSALS[move].get(k, ())))
                self.assertFalse(set(W04_CALLERS) & set(W04_RETIRED[move].get('moves', ())))
        # Nothing but the conditional operands differs between the committed list and the pre-W04b control.
        self.assertEqual((self.plist.moves, self.plist.abilities, self.plist.items, self.plist.retired),
                         (self.historical.moves, self.historical.abilities, self.historical.items, self.historical.retired))

    def test_each_setter_is_admitted_alone(self):
        for move in W04_MOVES:
            with self.subTest(move=move):
                self.assertEqual(self.found(self.m(0, 0, moves=(move, 'tackle')),
                                            self.m(1, 0, moves=('tackle',), item='leftovers')), ())
                self.assertIn(ported.Finding(0, 0, 'move', move, 'unported'),
                              self.found(self.m(0, 0, moves=(move,)), plist=self.without))

    def test_brick_break_next_to_a_screen_is_admitted_by_the_retirement(self):
        for screen in ('reflect', 'lightscreen'):
            with self.subTest(screen=screen):
                pool = (self.m(0, 0, moves=('brickbreak',)), self.m(7, 1, moves=(screen,)))
                self.assertEqual(self.found(*pool), ())
                self.assertIn(ported.Finding(0, 0, 'move', 'brickbreak', f'B00:brickbreak:invalid_with:move:{screen}'),
                              self.found(*pool, plist=self.without))

    def test_each_refusal_names_the_setter_and_the_operand(self):
        for move, operands in W04_REFUSALS.items():
            for other in operands.get('moves', ()):
                with self.subTest(move=move, other=other):
                    # The operand on another team of the same pool (pool-level), and on the setter's own holder.
                    for pool in ((self.m(0, 0, moves=(move,)), self.m(1, 0, moves=(other,))),
                                 (self.m(0, 0, moves=(move, other)),)):
                        self.assertIn(ported.Finding(0, 0, 'move', move, f'W04:{move}:invalid_with:move:{other}'),
                                      self.found(*pool))
            for ability in operands.get('abilities', ()):
                with self.subTest(move=move, ability=ability):
                    pool = (self.m(0, 0, moves=(move,)), self.m(1, 0, moves=('tackle',), ability=ability))
                    self.assertIn(ported.Finding(0, 0, 'move', move, f'W04:{move}:invalid_with:ability:{ability}'),
                                  self.found(*pool))
        # Every operand W04b retired: refused by name under the pre-W04b rules, and no W04 finding at all now (so an
        # operand still refused, or any other W04 refusal of the pool, fails).
        def w04(found):
            return [f for f in found if f.rule.startswith('W04:')]
        for move, operands in W04_RETIRED.items():
            for other in operands.get('moves', ()):
                with self.subTest(move=move, retired=other):
                    for pool in ((self.m(0, 0, moves=(move,)), self.m(1, 0, moves=(other,))),
                                 (self.m(0, 0, moves=(move, other)),)):
                        self.assertIn(ported.Finding(0, 0, 'move', move, f'W04:{move}:invalid_with:move:{other}'),
                                      self.found(*pool, plist=self.historical))
                        self.assertEqual(w04(self.found(*pool)), [])
            for ability in operands.get('abilities', ()):
                with self.subTest(move=move, retired=ability):
                    pool = (self.m(0, 0, moves=(move,)), self.m(1, 0, moves=('tackle',), ability=ability))
                    self.assertIn(ported.Finding(0, 0, 'move', move, f'W04:{move}:invalid_with:ability:{ability}'),
                                  self.found(*pool, plist=self.historical))
                    self.assertEqual(w04(self.found(*pool)), [])

    def test_unported_callers_stay_refused_on_their_own(self):
        """Of W04_CALLERS only Metronome is still unported. Sleep Talk is B00's; Gen 3 batch W27 (m15.json) ported Magic
        Coat and Snatch, so each is admitted on its own, and refused by name under the list without m15.json. All four
        stay refused next to a W04 setter (test_each_refusal_names_the_setter_and_the_operand)."""
        unported_callers, w27_callers = ('metronome',), ('magiccoat', 'snatch')
        self.assertEqual(sorted((*unported_callers, *w27_callers, 'sleeptalk')), sorted(W04_CALLERS))
        for other in unported_callers:
            with self.subTest(other=other):
                self.assertIn(ported.Finding(0, 0, 'move', other, 'unported'), self.found(self.m(0, 0, moves=(other,))))
        without_w27 = _list_without('m15.json')
        for other in w27_callers:
            with self.subTest(ported=other):
                self.assertEqual(self.found(self.m(0, 0, moves=(other,))), ())
                self.assertIn(ported.Finding(0, 0, 'move', other, 'unported'),
                              self.found(self.m(0, 0, moves=(other,)), plist=without_w27))
        self.assertEqual(self.found(self.m(0, 0, moves=('sleeptalk',))), ())

    def test_an_unrelated_existing_pool_is_unaffected(self):
        pool = (self.m(0, 0, moves=('tackle', 'surf', 'brickbreak'), item='leftovers'),
                self.m(1, 0, moves=('earthquake', 'thunderbolt', 'sleeptalk'), item='choiceband', ability='intimidate'))
        self.assertEqual(self.found(*pool), ())
        self.assertEqual(self.found(*pool, plist=self.without), ())
        self.assertEqual(self.plist.moves - self.without.moves, frozenset(W04_MOVES))
        self.assertEqual((self.plist.abilities, self.plist.items), (self.without.abilities, self.without.items))


# The 13 Past items (stay refused, with Berry Juice; input census via the B00 author report and test_refused_ids_stay_out).
PAST_ITEMS = frozenset(('berry berserkgene bitterberry burntberry goldberry iceberry mintberry miracleberry mysteryberry '
                        'pinkbow polkadotbow przcureberry psncureberry').split())


class SharedItemAdapterTests(unittest.TestCase):
    """Lineage 2: adapt_shared_item_vocabulary maps the shared-id item vocabulary (0 none, 1 the shared no-effect
    item, Mail, the 60 effect items) to what the list needs; check_vocabulary stays strict."""

    def setUp(self):
        self.plist = b00()
        raw = vocabulary_for(self.plist, *EXTRA)
        self.shared = dict(raw, items=['_none', ported.SHARED_NOEFFECT_ITEM, 'mail', *sorted(ported.GEN3_EFFECT_ITEMS)])
        self.pool = Pool(self.plist)

    def member(self, item_index, **kw):
        m = self.pool.member(0, 0, **kw)
        return m._replace(item=item_index)

    def test_literals(self):
        self.assertEqual(ported.GEN3_NOEFFECT_ITEMS, NOOP_ITEMS)
        self.assertEqual(ported.GEN3_NOEFFECT_ITEMS, self.plist.noop_items)
        self.assertEqual(len(ported.GEN3_EFFECT_ITEMS), 60)
        self.assertFalse(ported.GEN3_EFFECT_ITEMS & (NOOP_ITEMS | PAST_ITEMS | {'mail', 'berryjuice'}))
        plist = ported.load()
        self.assertIn(ported.MAIL, plist.items - plist.noop_items)
        self.assertLessEqual(plist.items - plist.noop_items, ported.GEN3_EFFECT_ITEMS | {ported.MAIL})
        if FULL_VOCABULARY_FIXTURE.exists():
            items = set(json.loads(FULL_VOCABULARY_FIXTURE.read_text(encoding='utf-8'))['vocabulary']['items'])
            if len(items) > 100:
                self.assertEqual(items - {'_none'}, NOOP_ITEMS | ported.GEN3_EFFECT_ITEMS | PAST_ITEMS
                                 | {'mail', 'berryjuice'})

    def test_shared_id_maps_to_an_admitted_noop_item_and_b00_refuses_mail(self):
        adapted = ported.adapt_shared_item_vocabulary(self.shared, ported=self.plist)
        self.assertEqual(self.shared['items'][1], ported.SHARED_NOEFFECT_ITEM)  # the input is not modified
        self.assertEqual(adapted['items'][1], min(NOOP_ITEMS))
        self.assertEqual(adapted['items'][2:], self.shared['items'][2:])
        self.assertEqual(adapted['items'][0], '_none')
        index = self.shared['items'].index
        self.assertEqual(ported.unported([self.member(1)], adapted, ported=self.plist, require_complete=True), ())
        self.assertEqual(ported.unported([self.member(index('leftovers'))], adapted, ported=self.plist), ())
        self.assertEqual(ported.unported([self.member(index('mail'))], adapted, ported=self.plist),
                         (ported.Finding(0, 0, 'item', 'mail', 'unported'),))
        self.assertEqual(ported.unported([self.member(index('quickclaw'))], adapted, ported=self.plist),
                         (ported.Finding(0, 0, 'item', 'quickclaw', 'unported'),))
        with self.assertRaisesRegex(ported.PortedFragmentError, 'outside the vocabulary'):
            ported.unported([self.member(len(self.shared['items']))], adapted, ported=self.plist)
        # The strict raw check is unchanged: it still refuses the shared-id vocabulary (54 raw names absent).
        with self.assertRaisesRegex(ported.PortedFragmentError, 'not vocabulary ids'):
            self.plist.check_vocabulary(self.shared)

    def test_the_repository_list_accepts_the_shared_id_vocabulary(self):
        plist = ported.load()
        vocabulary = {key: ['_none', *sorted(ids - {'_none'})] for key, ids in plist.referenced_ids().items()}
        vocabulary['items'] = list(self.shared['items'])
        self.assertEqual(ported.adapt_shared_item_vocabulary(vocabulary, ported=plist)['items'][1], min(NOOP_ITEMS))

    def test_anything_else_is_refused(self):
        items = self.shared['items']
        effect = sorted(ported.GEN3_EFFECT_ITEMS)
        cases = {
            'id 1 another name': (['_none', 'pokeball', 'mail', *effect], 'must start with'),
            'id 0 not none': (['#noeffect', '_none', 'mail', *effect], 'must start with'),
            'raw no-effect name': (items + ['pokeball'], 'raw no-effect names'),
            'duplicate': (items + ['mail'], 'repeat a name'),
            'missing effect item': ([i for i in items if i != 'leftovers'], r"missing \['leftovers'\]"),
            'missing mail': ([i for i in items if i != 'mail'], r"missing \['mail'\]"),
            'berry juice': (items + ['berryjuice'], r"unexpected \['berryjuice'\]"),
            'not strings': (items[:-1] + [7], "lacks a 'items' name list"),
        }
        for label, (value, message) in cases.items():
            with self.subTest(label):
                with self.assertRaisesRegex(ported.PortedFragmentError, message):
                    ported.adapt_shared_item_vocabulary(dict(self.shared, items=value), ported=self.plist)
        with self.assertRaisesRegex(ported.PortedFragmentError, 'must be a mapping'):
            ported.adapt_shared_item_vocabulary(None, ported=self.plist)
        with self.assertRaisesRegex(ported.PortedFragmentError, "not shared-id vocabulary ids: .*'tackle'"):
            ported.adapt_shared_item_vocabulary(dict(self.shared, moves=['_none']), ported=self.plist)

    def test_a_list_that_cannot_back_the_shared_id_is_refused(self):
        # Not every one of the 54 admitted as a no-op item.
        thin = ported.build([('a.json', fragment('A', moves=[entry('tackle')]))])
        with self.assertRaisesRegex(ported.PortedFragmentError, 'needs all 54 items admitted as no-op'):
            ported.adapt_shared_item_vocabulary(self.shared, ported=thin)
        # A conditional naming one of the 54 cannot be judged on the collapsed id.
        ruled = ported.build([(FRAGMENT.name, b00_doc()), ('z.json', fragment('Z', conditional=[
            {'id': 'pokeball', 'kind': 'item', 'invalid_if_holder': [{'species': ['snorlax']}], 'reason': 'r'}]))])
        with self.assertRaisesRegex(ported.PortedFragmentError, r"conditional Z:pokeball names no-effect items \['pokeball'\]"):
            ported.adapt_shared_item_vocabulary(self.shared, ported=ruled)
        operand = ported.build([(FRAGMENT.name, b00_doc()), ('z.json', fragment('Z', conditional=[
            {'id': 'leftovers', 'kind': 'item', 'invalid_with': {'items': ['masterball']}, 'reason': 'r'}]))])
        with self.assertRaisesRegex(ported.PortedFragmentError, 'conditional Z:leftovers names no-effect items'):
            ported.adapt_shared_item_vocabulary(self.shared, ported=operand)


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
