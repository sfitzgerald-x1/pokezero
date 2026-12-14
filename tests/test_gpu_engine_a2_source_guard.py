"""The A2 source guard on synthetic sources: one refusal per family, by name; a clean pass; a corrected-reader pass; the
input refusals. The readers are the ACTUAL readers of this head (pokezero.own_moves and, where JAX loads, the wire
reader gpu_engine.private_self_moves.parse_own_moves); the effect scan is a hand table standing in for the mechanics
checkout's (the real scan and the citations run where a 24c80eef checkout exists)."""
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from gpu_engine import a2_source_guard as G

HAS_JAX = importlib.util.find_spec('jax') is not None


def _move(name, pp, *, target='normal', category='Physical', text='', **flags):
    return dict(dict(name=name, pp=pp, target=target, category=category, text=text, forceSwitch=False, selfSwitch=False,
                     charge=False, recharge=False, locked=False, recoil=False), **flags)


MOVES = {
    'bodyslam': _move('Body Slam', 15), 'tackle': _move('Tackle', 35), 'growl': _move('Growl', 40, category='Status'),
    'leer': _move('Leer', 30, category='Status'), 'scratch': _move('Scratch', 35),
    'thunderbolt': _move('Thunderbolt', 15, category='Special'), 'surf': _move('Surf', 15, category='Special'),
    'icebeam': _move('Ice Beam', 10, category='Special'), 'earthquake': _move('Earthquake', 10, target='allAdjacent'),
    'rest': _move('Rest', 10, target='self', category='Status'), 'calmmind': _move('Calm Mind', 20, target='self', category='Status'),
    'transform': _move('Transform', 10, category='Status', text='onHit: function(target, pokemon) { return pokemon.transformInto(target); }'),
    'roleplay': _move('Role Play', 10, category='Status', text='onHit: function(t, s) { s.setAbility(t.ability, t); }'),
    'skillswap': _move('Skill Swap', 10, category='Status', text='onHit: function(t, s) { return this.skillSwap(s, t); }'),
    'spite': _move('Spite', 10, category='Status', text='onHit: function(t) { t.deductPP(t.lastMove.id, roll); }'),
    'grudge': _move('Grudge', 5, target='self', category='Status', text='onFaint: function() { moveSlot.pp = 0; }'),
    'roar': _move('Roar', 20, category='Status', forceSwitch=True),
    'whirlwind': _move('Whirlwind', 20, category='Status', forceSwitch=True),
    'batonpass': _move('Baton Pass', 40, target='self', category='Status', selfSwitch=True),
    'outrage': _move('Outrage', 15, target='randomNormal', locked=True),
    'solarbeam': _move('Solar Beam', 10, category='Special', charge=True),
    'hyperbeam': _move('Hyper Beam', 5, category='Special', recharge=True),
    'mimic': _move('Mimic', 10, category='Status', text='onHit: function() { this.moveSlots[i] = {pp: move.pp}; }'),
    'doubleedge': _move('Double-Edge', 15, recoil=True),
    'sleeptalk': _move('Sleep Talk', 10, target='self', category='Status',
                       text='onHit: function(pokemon) { const pp = moveSlot.pp; this.actions.useMove(m, pokemon); }'),
    'pursuit': _move('Pursuit', 20, category='Physical', text='onFoeBeforeSwitchOut: function() { source.deductPP(move.id); }'),
    'encore': _move('Encore', 5, category='Status', text='onStart: function() { if (moveSlot.pp <= 0) return false; }'),
}
ABILITIES = {'pressure': dict(name='Pressure', text='onDeductPP: function(target, source) { return 1; }'),
             'trace': dict(name='Trace', text='onStart: function(pokemon) { pokemon.setAbility(ability, target); }'),
             'limber': dict(name='Limber', text=''), 'synchronize': dict(name='Synchronize', text=''),
             'rockhead': dict(name='Rock Head', text=''), 'thickfat': dict(name='Thick Fat', text=''),
             'keeneye': dict(name='Keen Eye', text=''), 'levitate': dict(name='Levitate', text='')}
ITEMS = {'leftovers': dict(name='Leftovers', text=''), 'leppaberry': dict(name='Leppa Berry', text='onEat: function() { moveSlot.pp += 10; }')}


def scan(_root, wanted):
    return {'moves': {m: MOVES.get(m) for m in wanted['moves']},
            'abilities': {a: ABILITIES.get(a) for a in wanted['abilities']},
            'items': {i: ITEMS.get(i) for i in wanted['items']}}


def source(*sets):
    """A synthetic source: (species, moves, ability, item) per set."""
    universes = {}
    for species, moves, ability, item in sets:
        universes.setdefault(species, SimpleNamespace(species=species, level=80, variants=[]))
        universes[species].variants.append(SimpleNamespace(species=species, level=80, moves=tuple(moves), ability=ability,
                                                           item=item))
    return SimpleNamespace(metadata=SimpleNamespace(source_hash='synthetic'), universes=universes, species_metadata={})


PLAIN = (('Snorlax', ('bodyslam', 'rest', 'earthquake', 'calmmind'), 'thickfat', 'leftovers'),
         ('Starmie', ('surf', 'icebeam', 'thunderbolt', 'rest'), 'keeneye', 'leftovers'))
ZAPDOS = ('Zapdos', ('thunderbolt', 'rest', 'calmmind', 'icebeam'), 'pressure', 'leftovers')
DITTO = ('Ditto', ('transform',), 'limber', 'leftovers')


def readers():
    out = {'own_moves': G.own_moves_reader}
    if HAS_JAX:
        out['wire'] = G.wire_reader
    return out


def corrected_readers():
    """The readers with the two December fixes emulated: after a foe's -transform into our Pokemon whose request states
    Pressure, the history the reader sees carries the foe's Pressure; a move line tagged [from] Pursuit (Pursuit on a
    switching foe) reads as the Pokemon's own Pursuit."""
    def fix(lines, request):
        pressure = {f"p1a: {row['ident'].split(':', 1)[1].strip()}" for row in request['side']['pokemon']
                    if row.get('baseAbility') == 'pressure'}
        out, requests = [], {}
        for line in lines:
            out.append(line.replace('|[from] Pursuit', '') if line.endswith('|[from] Pursuit') else line)
            parts = line.split('|')
            if len(parts) > 3 and parts[1] == '-transform' and parts[2].startswith('p2a') and parts[3] in pressure:
                out.append(f'|-ability|{parts[2]}|Pressure')
        return tuple(out)
    return {name: (lambda reader: lambda lines, request, maximum: reader(fix(lines, request), request, maximum))(reader)
            for name, reader in readers().items()}


def guard(src, *, readers_=None):
    with tempfile.TemporaryDirectory() as root:
        return G.run('synthetic', root, None, readers=readers_ or readers(), load=lambda _n, _r: src, scan=scan)


def statuses(document):
    return {c['name']: c['status'] for c in document['combinations']}


class SourceGuardTests(unittest.TestCase):
    def test_a_clean_source_passes(self):
        code, document = guard(source(*PLAIN, ZAPDOS))
        self.assertEqual(code, G.PASS, document['refusals'])
        self.assertEqual(statuses(document)['PRESSURE_UNCERTAIN'], G.SUPPORTED)
        self.assertEqual(statuses(document)['ACQUIRED_PRESSURE_INTERRUPT'], G.ABSENT)
        self.assertEqual(document['schema'], G.SCHEMA)

    def test_a_partial_pressure_species_is_refused(self):
        code, document = guard(source(*PLAIN, ('Aerodactyl', ('earthquake', 'rest', 'bodyslam', 'calmmind'), 'pressure', 'leftovers'),
                                      ('Aerodactyl', ('earthquake', 'rest', 'bodyslam', 'calmmind'), 'rockhead', 'leftovers')))
        self.assertEqual(code, G.REFUSE)
        self.assertIn('REFUSE_PRESSURE_UNCERTAIN', document['refusals'])
        check = next(c for c in document['combinations'] if c['name'] == 'PRESSURE_UNCERTAIN')['check']
        self.assertTrue(check['rule_cite'] and check['suffix_sha256'])
        self.assertEqual(check['failed'], 1)

    def test_transform_into_a_pressure_holder_is_refused(self):
        code, document = guard(source(*PLAIN, ZAPDOS, DITTO))
        self.assertEqual(code, G.REFUSE)
        self.assertEqual(document['refusals'], ['REFUSE_ACQUIRED_PRESSURE_INTERRUPT'])

    def test_a_pressure_holder_with_a_phazing_move_is_refused(self):
        suicune = ('Suicune', ('surf', 'roar', 'calmmind', 'rest'), 'pressure', 'leftovers')
        code, document = guard(source(*PLAIN, suicune, DITTO))
        self.assertEqual(code, G.REFUSE)
        self.assertIn('REFUSE_ACQUIRED_PRESSURE_FORCED_EXIT', document['refusals'])
        # without an acquisition route the same holder is supported: the owner knows an always-Pressure species
        code, document = guard(source(*PLAIN, suicune))
        self.assertEqual(code, G.PASS, document['refusals'])

    def test_skill_swap_is_refused_and_role_play_is_announced(self):
        swapper = ('Swapper', ('skillswap', 'surf', 'icebeam', 'rest'), 'levitate', 'leftovers')
        code, document = guard(source(*PLAIN, ZAPDOS, swapper))
        self.assertEqual(code, G.REFUSE)
        self.assertIn('REFUSE_SKILL_SWAP_PRESSURE', document['refusals'])
        player = ('Player', ('roleplay', 'surf', 'icebeam', 'rest'), 'levitate', 'leftovers')
        code, document = guard(source(*PLAIN, ZAPDOS, player))
        self.assertEqual(statuses(document)['ROLE_PLAY_PRESSURE'], G.SUPPORTED, document['refusals'])

    def test_spite_grudge_and_leppa_are_refused(self):
        cases = {
            'spite': ('Spiter', ('spite', 'surf', 'icebeam', 'rest'), 'levitate', 'leftovers'),
            'grudge': ('Grudger', ('grudge', 'surf', 'icebeam', 'rest'), 'levitate', 'leftovers'),
            'leppa': ('Berry', ('surf', 'icebeam', 'thunderbolt', 'rest'), 'levitate', 'leppaberry'),
        }
        for name, carrier in cases.items():
            with self.subTest(name):
                code, document = guard(source(*PLAIN, carrier))
                self.assertEqual(code, G.REFUSE)
                self.assertIn('REFUSE_NONMOVE_PP_EVENT', document['refusals'])
                self.assertIn('REFUSE_NONMOVE_PP_TOKEN', document['refusals'])

    def test_locked_requests_without_pp(self):
        code, document = guard(source(*PLAIN, ('Dragon', ('outrage', 'earthquake', 'rest', 'calmmind'), 'keeneye', 'leftovers')))
        self.assertEqual(code, G.REFUSE)
        self.assertIn('REFUSE_LOCKED_REQUEST_PP', document['refusals'])
        exempt = source(*PLAIN, ('Sunflora', ('solarbeam', 'rest', 'calmmind', 'bodyslam'), 'keeneye', 'leftovers'),
                        ('Slaking', ('hyperbeam', 'earthquake', 'bodyslam', 'rest'), 'keeneye', 'leftovers'))
        code, document = guard(exempt)
        self.assertEqual(code, G.PASS, document['refusals'])
        self.assertEqual(statuses(document)['LOCKED_REQUEST_PP'], G.SUPPORTED)

    def test_baton_pass_against_pressure_is_supported(self):
        code, document = guard(source(*PLAIN, ZAPDOS, ('Passer', ('batonpass', 'surf', 'calmmind', 'rest'), 'keeneye', 'leftovers')))
        self.assertEqual(statuses(document)['SELF_EXIT_PP'], G.SUPPORTED, document['refusals'])

    def test_sleep_talk_into_pressure_is_supported(self):
        talker = ('Talker', ('sleeptalk', 'surf', 'rest', 'calmmind'), 'keeneye', 'leftovers')
        code, document = guard(source(*PLAIN, ZAPDOS, talker))
        self.assertEqual(statuses(document)['CALLER_PP'], G.SUPPORTED, document['refusals'])
        check = next(c for c in document['combinations'] if c['name'] == 'CALLER_PP')['check']
        self.assertEqual(check['instances'], 2)   # into a Pressure holder and into a foe without it

    def test_pursuit_on_a_switching_foe_is_judged_behaviourally(self):
        pursuer = ('Pursuer', ('pursuit', 'bodyslam', 'rest', 'calmmind'), 'keeneye', 'leftovers')
        code, document = guard(source(*PLAIN, pursuer))
        # The current readers state no PP after a move line tagged [from] Pursuit, and the simulator's is exact.
        self.assertEqual(statuses(document)['PURSUIT_SWITCH_PP'], G.REFUSED)
        self.assertIn('REFUSE_PURSUIT_SWITCH_PP', document['refusals'])

    def test_encore_is_enrolled_as_reading_pp_only(self):
        code, document = guard(source(*PLAIN, ('Encorer', ('encore', 'surf', 'rest', 'calmmind'), 'keeneye', 'leftovers')))
        self.assertEqual(code, G.PASS, document['refusals'])

    def test_closed_world_refuses_an_untabled_effect(self):
        code, document = guard(source(*PLAIN, ('Copier', ('mimic', 'surf', 'icebeam', 'rest'), 'keeneye', 'leftovers')))
        self.assertEqual(code, G.REFUSE)
        self.assertEqual(document['refusals'], ['REFUSE_UNTABLED_EFFECT'])
        tokens = next(c for c in document['combinations'] if c['name'] == 'UNTABLED_EFFECT')['evidence']['tokens']
        self.assertEqual(tokens, [{'kind': 'move', 'id': 'mimic', 'markers': ['pp']}])
        code, document = guard(source(*PLAIN, ('Unknown', ('surf', 'notamove', 'icebeam', 'rest'), 'keeneye', 'leftovers')))
        self.assertIn('REFUSE_UNTABLED_EFFECT', document['refusals'])

    def test_december_composition_before_and_after_the_fix(self):
        """The bound source's relevant composition (census at 24c80eef): Transform on Ditto and some Mew sets, 15
        always-Pressure species, Trace, Roar and Whirlwind on non-Pressure species, Baton Pass, Sleep Talk, Pursuit, Solar
        Beam and Hyper Beam. Refused by name before the two reader fixes; passes with them."""
        pressure = [(n, ('thunderbolt', 'rest', 'calmmind', 'icebeam'), 'pressure', 'leftovers') for n in (
            'Absol', 'Articuno', 'Deoxys', 'Deoxys-Attack', 'Deoxys-Defense', 'Deoxys-Speed', 'Dusclops', 'Entei', 'Ho-Oh',
            'Lugia', 'Mewtwo', 'Moltres', 'Raikou', 'Suicune', 'Zapdos')]
        december = source(*PLAIN, *pressure, DITTO,
                          ('Mew', ('transform', 'surf', 'icebeam', 'calmmind'), 'synchronize', 'leftovers'),
                          ('Mew', ('surf', 'icebeam', 'calmmind', 'rest'), 'synchronize', 'leftovers'),
                          ('Gardevoir', ('surf', 'icebeam', 'calmmind', 'rest'), 'trace', 'leftovers'),
                          ('Skarmory', ('whirlwind', 'bodyslam', 'rest', 'calmmind'), 'keeneye', 'leftovers'),
                          ('Blastoise', ('roar', 'surf', 'icebeam', 'rest'), 'keeneye', 'leftovers'),
                          ('Jolteon', ('batonpass', 'thunderbolt', 'calmmind', 'rest'), 'keeneye', 'leftovers'),
                          ('Snorlax', ('sleeptalk', 'bodyslam', 'rest', 'calmmind'), 'thickfat', 'leftovers'),
                          ('Tyranitar', ('pursuit', 'earthquake', 'bodyslam', 'rest'), 'keeneye', 'leftovers'),
                          ('Sunflora', ('solarbeam', 'rest', 'calmmind', 'bodyslam'), 'keeneye', 'leftovers'),
                          ('Slaking', ('hyperbeam', 'earthquake', 'bodyslam', 'doubleedge'), 'keeneye', 'leftovers'))
        code, before = guard(december)
        self.assertEqual((code, before['refusals']), (G.REFUSE, ['REFUSE_ACQUIRED_PRESSURE_INTERRUPT', 'REFUSE_PURSUIT_SWITCH_PP']))
        check = next(c for c in before['combinations'] if c['name'] == 'ACQUIRED_PRESSURE_INTERRUPT')['check']
        self.assertEqual(check['instances'], 2 * 15)
        self.assertEqual(check['failed'], 2 * 15)
        code, after = guard(december, readers_=corrected_readers())
        self.assertEqual((code, after['refusals']), (G.PASS, []))
        self.assertEqual(statuses(after)['TRACE_PRESSURE'], G.SUPPORTED)
        self.assertEqual(statuses(after)['CALLER_PP'], G.SUPPORTED)
        self.assertEqual(statuses(after)['ACQUIRED_PRESSURE_FORCED_EXIT'], G.ABSENT)


class InputRefusalTests(unittest.TestCase):
    def test_an_unreadable_root_is_refused(self):
        code, document = G.run('synthetic', '/nonexistent/root', None, readers=readers(), load=lambda *_: source(*PLAIN), scan=scan)
        self.assertEqual(code, G.INPUT_REFUSED)
        self.assertTrue(document['error'])

    def test_an_unverifiable_source_is_refused(self):
        def load(_name, _root):
            raise ValueError('source hash differs from the pin')
        with tempfile.TemporaryDirectory() as root:
            code, document = G.run('sets-24c80eef', root, None, readers=readers(), load=load, scan=scan)
        self.assertEqual(code, G.INPUT_REFUSED)
        self.assertIn('does not verify', document['error'])

    def test_a_failed_effect_scan_is_refused(self):
        def broken(_root, _wanted):
            raise G.GuardInputError('effect scan failed')
        with tempfile.TemporaryDirectory() as root:
            code, _ = G.run('synthetic', root, None, readers=readers(), load=lambda *_: source(*PLAIN), scan=broken)
        self.assertEqual(code, G.INPUT_REFUSED)

    def test_a_citation_that_does_not_hold_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            for path, line, _text in G.CITES.values():
                target = Path(root) / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text('\n' * (line + 2))
            with self.assertRaises(G.GuardInputError):
                G.verify_citations(Path(root))

    def test_the_cli_writes_guard_json_on_every_exit(self):
        with tempfile.TemporaryDirectory() as out:
            path = Path(out) / 'guard.json'
            code = G.main(['--set-source', 'sets-24c80eef', '--root', '/nonexistent/root', '--out', str(path)])
            self.assertEqual(code, G.INPUT_REFUSED)
            document = json.loads(path.read_text())
            self.assertEqual(document['schema'], G.SCHEMA)
            self.assertEqual(document['combinations'], [])


@unittest.skipUnless(os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT') or os.environ.get('POKEZERO_SHOWDOWN_ROOT'),
                     'a pokemon-showdown checkout at the mechanics revision is needed')
class MechanicsCheckoutTests(unittest.TestCase):
    def root(self):
        for variable in ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT'):
            root = os.environ.get(variable)
            if root and (Path(root) / 'data' / 'mods' / 'gen3' / 'abilities.ts').is_file():
                return Path(root)
        self.skipTest('no checkout')

    def test_every_citation_holds_at_the_mechanics_revision(self):
        root = self.root()
        try:
            G.verify_citations(root)
        except G.GuardInputError as error:
            self.skipTest(f'checkout is not at {G.MECHANICS_REVISION[:8]}: {error}')

    def test_the_real_scan_classifies_the_enrolled_tokens(self):
        root = self.root()
        if not (root / 'dist' / 'sim' / 'index.js').is_file():
            self.skipTest('no built simulator')
        scanned = G.scan_effects(root, {'moves': {'transform', 'roleplay', 'skillswap', 'spite', 'grudge', 'roar', 'whirlwind',
                                                  'batonpass', 'outrage', 'solarbeam', 'hyperbeam', 'bodyslam'},
                                        'abilities': {'pressure', 'trace', 'thickfat'}, 'items': {'leppaberry', 'leftovers'}})
        mark = lambda kind, group, token: G.markers(kind, scanned[group][token])
        self.assertIn('transfer', mark('move', 'moves', 'transform'))
        self.assertIn('transfer', mark('move', 'moves', 'roleplay'))
        self.assertIn('transfer', mark('move', 'moves', 'skillswap'))
        self.assertIn('pp', mark('move', 'moves', 'spite'))
        self.assertIn('pp', mark('move', 'moves', 'grudge'))
        self.assertIn('exit', mark('move', 'moves', 'roar'))
        self.assertIn('exit', mark('move', 'moves', 'batonpass'))
        self.assertEqual(G.lock_kind(scanned['moves']['outrage']), 'lock')
        self.assertEqual(G.lock_kind(scanned['moves']['solarbeam']), 'charge')
        self.assertEqual(G.lock_kind(scanned['moves']['hyperbeam']), 'recharge')
        self.assertEqual(mark('move', 'moves', 'bodyslam'), frozenset())
        self.assertIn('pp', mark('ability', 'abilities', 'pressure'))
        self.assertIn('transfer', mark('ability', 'abilities', 'trace'))
        self.assertIn('pp', mark('item', 'items', 'leppaberry'))
        self.assertEqual(mark('item', 'items', 'leftovers'), frozenset())


if __name__ == '__main__':
    unittest.main()
