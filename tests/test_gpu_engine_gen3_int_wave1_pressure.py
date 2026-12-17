"""Wave-1 integration, part B: Curse's Pressure target in every consumer, decided at the declaration.

Rule (pinned simulator): Curse targets the foe only when its user is Ghost by its CURRENT types at the moment of use
(data/mods/gen4/moves.ts:271-281 onModifyMove, inherited by Gen 3; data/mods/gen3/scripts.ts:163-210 runs it before
getMoveTargets and the DeductPP loop); then Pressure charges one extra PP (sim/pokemon.ts:867-876 pressureTargets;
data/mods/gen4/abilities.ts:377-380). For any other user Curse is self-targeted and Pressure charges nothing extra. A move
called by Sleep Talk charges the extra to Sleep Talk where the revision's registry says so (24c80eef: yes; f76228a1: no).
The engine's own arithmetic is gpu_engine/pressure.cost.

Consumers covered, each by a non-Ghost Curse, a Ghost Curse, a type change before the use (to Ghost and from Ghost), a
Sleep-Talk-called Curse for both, a transformed user, a traced Pressure holder, and a history whose FINAL type differs
from the type at the declaration:
- pokezero.own_moves (OwnMoveHistory / own_move_states) and gpu_engine.phase_d_constructor_rules.own_pp_carry: pure
  Python, real protocol histories (no JAX);
- gpu_engine.constructor_worlds: line_facts (per-declaration Ghost status, the copied ledger) and fill_peer_pressure's
  target rule (_declared_foe_target) and copied_charges' refusal;
- gpu_engine.public_moves.record_move: the device public PP ledger (user_is_ghost, the species fallback, the named
  refusal CURSE_TARGET_UNDECIDED).
SharedTableAgreementTests checks the four consumers' target rule against pressure.cost on one table of cases.
"""
import importlib.util
import json
import unittest
from types import SimpleNamespace as NS

HAS_JAX = importlib.util.find_spec("jax") is not None

APRIL = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
DECEMBER = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
# The bound source's always-Pressure species, as own_moves.pressure_species returns it (a frozenset of ids). Porygon2 is
# deliberately absent: its Pressure is only ever a Trace copy, made public by the -ability line.
PRESSURE_SPECIES = frozenset(('absol', 'dusclops'))

MAX = {'bodyslam': 24, 'curse': 16, 'sleeptalk': 16, 'rest': 16, 'thunderbolt': 24, 'hypnosis': 32, 'shadowball': 24,
       'return': 32, 'transform': 16, 'surf': 24, 'icebeam': 16, 'recover': 32}
TEAM = (('Snorlax', ('bodyslam', 'curse', 'sleeptalk', 'rest')),
        ('Gengar', ('curse', 'sleeptalk', 'thunderbolt', 'hypnosis')),
        ('Kecleon', ('curse', 'shadowball', 'return', 'sleeptalk')),
        ('Ditto', ('transform',)),
        ('Dusclops', ('curse', 'shadowball', 'rest', 'sleeptalk')),
        ('Starmie', ('surf', 'icebeam', 'recover', 'thunderbolt')))
COPIED = ('curse', 'shadowball', 'rest', 'sleeptalk')   # a transformed Ditto's copied slots (5 PP each)
START = ('|player|p1|Us||', '|player|p2|Them||', '|gen|3', '|tier|[Gen 3] Random Battle', '|start',
         '|switch|p1a: Snorlax|Snorlax, L80|400/400', '|switch|p2a: Absol|Absol, L80|100/100', '|turn|1')


def request(active, pp=None, *, rqid=1, force=False, fainted=(), copied=False):
    """The owner's (p1) request: `active` the active species (None: none), `pp` its {move: pp}; `copied`: the active is a
    transformed Ditto whose request lists COPIED at 5 PP."""
    rows = []
    for name, moves in TEAM:
        rows.append({'ident': f'p1: {name}', 'details': f'{name}, L80', 'condition': '0 fnt' if name in fainted else '300/300',
                     'active': name == active, 'moves': list(COPIED if (copied and name == active) else moves),
                     'baseAbility': 'none', 'item': 'leftovers', 'stats': {'atk': 1, 'def': 1, 'spa': 1, 'spd': 1, 'spe': 1}})
    out = {'rqid': rqid, 'side': {'id': 'p1', 'name': 'Us', 'pokemon': rows}}
    if force:
        out['forceSwitch'] = [True]
    elif active is not None:
        ids = COPIED if copied else dict(TEAM)[active]
        out['active'] = [{'moves': [{'move': m, 'id': m, 'pp': (pp or {}).get(m, 5 if copied else MAX[m]),
                                     'maxpp': 5 if copied else MAX[m]} for m in ids]}]
    return out


def line(packet):
    return '|request|' + json.dumps(packet)


def scenario(actor, body, *, foe='Absol', leave='roar'):
    """(lines, final request): Snorlax leads (request 1); `actor` (if not Snorlax) switches in and gets request 2; then
    `body`; then the actor leaves before any later request of its own (dragged by Roar, or fainted), so its ledger is the
    request-2 snapshot minus exactly the public charges in `body`."""
    lines = START + (line(request('Snorlax', rqid=1)),)
    if foe != 'Absol':
        lines += (f'|switch|p2a: {foe}|{foe}, L80|100/100',)
    if actor != 'Snorlax':
        lines += (f'|switch|p1a: {actor}|{actor}, L80|300/300', '|turn|2', line(request(actor, rqid=2)))
    lines += tuple(body)
    if leave == 'roar':
        lines += (f'|move|p2a: {foe}|Roar|p1a: {actor}', '|drag|p1a: Starmie|Starmie, L80|300/300', '|turn|3')
        return lines, request('Starmie', rqid=3)
    lines += (f'|-damage|p1a: {actor}|0 fnt', f'|faint|p1a: {actor}', line(request(None, rqid=3, force=True, fainted=(actor,))),
              '|switch|p1a: Starmie|Starmie, L80|300/300', '|turn|3')
    return lines, request('Starmie', rqid=4, fainted=(actor,))


def own(lines, current, revision):
    from pokezero.own_moves import own_move_states
    return {s.ident: s for s in own_move_states(tuple(lines) + (line(current),), current, maximum_pp=MAX.__getitem__,
                                                pressure_species=PRESSURE_SPECIES, simulator_revision=revision)}


def carry(lines, current, revision, **kw):
    from gpu_engine.phase_d_constructor_rules import own_pp_carry
    return own_pp_carry(tuple(lines) + (line(current),), current, MAX, simulator_revision=revision,
                        pressure_species=PRESSURE_SPECIES, **kw)


def pp(states, who, move):
    s = states[who]
    assert s.pp is not None, (who, s.reason)
    return dict(zip(s.moves, s.pp))[move]


# ---------------------------------------------------------------------------------------------------------------------
# Case table shared by the own-ledger consumers: (name, actor, body, foe, leave, {(member, move): (April, December)}).
# Gen 3 Color Change prints |-start|X|typechange|T|[from] ability: Color Change (src/pokezero/belief.py reads the same).
CURSE_INTO_ABSOL = '|move|p1a: {0}|Curse|p2a: Absol'
OWN_CASES = (
    ('non-Ghost Curse: no extra', 'Snorlax', ('|move|p1a: Snorlax|Curse|p1a: Snorlax',), 'Absol', 'roar',
     {('snorlax', 'curse'): (15, 15)}),
    ('Ghost Curse: extra', 'Gengar', ('|move|p1a: Gengar|Curse|p2a: Absol', '|-start|p2a: Absol|Curse|[of] p1a: Gengar',
                                      '|-damage|p1a: Gengar|150/300'), 'Absol', 'roar',
     {('gengar', 'curse'): (14, 14)}),
    ('Color Change to Ghost before the use: extra', 'Kecleon',
     ('|move|p2a: Absol|Shadow Ball|p1a: Kecleon', '|-damage|p1a: Kecleon|200/300',
      '|-start|p1a: Kecleon|typechange|Ghost|[from] ability: Color Change',
      '|move|p1a: Kecleon|Curse|p2a: Absol', '|-start|p2a: Absol|Curse|[of] p1a: Kecleon'), 'Absol', 'faint',
     {('kecleon', 'curse'): (14, 14)}),
    ('Conversion-style untagged typechange to Ghost: extra', 'Kecleon',
     ('|-start|p1a: Kecleon|typechange|Ghost', '|move|p1a: Kecleon|Curse|p2a: Absol'), 'Absol', 'roar',
     {('kecleon', 'curse'): (14, 14)}),
    ('from Ghost to Normal before the use: no extra', 'Kecleon',
     ('|-start|p1a: Kecleon|typechange|Ghost|[from] ability: Color Change',
      '|move|p2a: Absol|Return|p1a: Kecleon', '|-start|p1a: Kecleon|typechange|Normal|[from] ability: Color Change',
      '|move|p1a: Kecleon|Curse|p1a: Kecleon'), 'Absol', 'faint',
     {('kecleon', 'curse'): (15, 15)}),
    ('a Ghost species typechanged away (Gengar to Normal): no extra', 'Gengar',
     ('|-start|p1a: Gengar|typechange|Normal', '|move|p1a: Gengar|Curse|p1a: Gengar'), 'Absol', 'roar',
     {('gengar', 'curse'): (15, 15)}),
    ('FINAL type differs: Normal at the declaration, Ghost afterwards: no extra', 'Kecleon',
     ('|move|p1a: Kecleon|Curse|p1a: Kecleon', '|move|p2a: Absol|Shadow Ball|p1a: Kecleon',
      '|-start|p1a: Kecleon|typechange|Ghost|[from] ability: Color Change'), 'Absol', 'faint',
     {('kecleon', 'curse'): (15, 15)}),
    ('FINAL type differs: Ghost at the declaration, Normal afterwards: extra', 'Kecleon',
     ('|-start|p1a: Kecleon|typechange|Ghost|[from] ability: Color Change', '|move|p1a: Kecleon|Curse|p2a: Absol',
      '|move|p2a: Absol|Return|p1a: Kecleon', '|-start|p1a: Kecleon|typechange|Normal|[from] ability: Color Change'),
     'Absol', 'faint',
     {('kecleon', 'curse'): (14, 14)}),
    ('Sleep-Talk-called non-Ghost Curse: Sleep Talk pays nothing extra', 'Snorlax',
     ('|move|p1a: Snorlax|Rest|p1a: Snorlax', '|-status|p1a: Snorlax|slp|[from] move: Rest',
      '|move|p1a: Snorlax|Sleep Talk|p1a: Snorlax', '|move|p1a: Snorlax|Curse|p1a: Snorlax|[from]Sleep Talk'), 'Absol', 'roar',
     {('snorlax', 'sleeptalk'): (15, 15), ('snorlax', 'curse'): (16, 16), ('snorlax', 'rest'): (15, 15)}),
    ('Sleep-Talk-called Ghost Curse: Sleep Talk pays the extra at December only', 'Gengar',
     ('|-status|p1a: Gengar|slp', '|move|p1a: Gengar|Sleep Talk|p1a: Gengar',
      '|move|p1a: Gengar|Curse|p2a: Absol|[from]Sleep Talk'), 'Absol', 'roar',
     {('gengar', 'sleeptalk'): (15, 14), ('gengar', 'curse'): (16, 16)}),
    ('traced Pressure: Ghost Curse pays the extra, the holder announced by Trace', 'Dusclops',
     ('|-ability|p2a: Porygon2|Pressure|[from] ability: Trace|[of] p1a: Dusclops', '|move|p1a: Dusclops|Curse|p2a: Porygon2'),
     'Porygon2', 'roar',
     {('dusclops', 'curse'): (14, 14)}),
    ('no Pressure anywhere: a Ghost Curse costs 1', 'Gengar', ('|move|p1a: Gengar|Curse|p2a: Porygon2',), 'Porygon2', 'roar',
     {('gengar', 'curse'): (15, 15)}),
)


class FieldTypesTests(unittest.TestCase):
    """own_moves.FieldTypes, the history fold every own-ledger and constructor consumer reads (pure)."""

    def test_species_typechange_transform_and_reset(self):
        from pokezero.own_moves import FieldTypes
        t = FieldTypes()
        self.assertIsNone(t.is_ghost('p1'))                       # nothing named yet: undecidable
        fold = lambda raw: t.line(raw.split('|'))
        fold('|switch|p1a: Kecleon|Kecleon, L80|300/300'); fold('|switch|p2a: Gengar|Gengar, L80|100/100')
        self.assertEqual((t.is_ghost('p1'), t.is_ghost('p2')), (False, True))
        fold('|-start|p1a: Kecleon|typechange|Ghost|[from] ability: Color Change')
        self.assertIs(t.is_ghost('p1'), True)
        fold('|-start|p1a: Kecleon|typechange|Psychic/Ghost')
        self.assertIs(t.is_ghost('p1'), True)
        fold('|-end|p1a: Kecleon|typechange')
        self.assertIs(t.is_ghost('p1'), False)
        fold('|-start|p2a: Gengar|typechange|Normal')
        self.assertIs(t.is_ghost('p2'), False)
        fold('|switch|p1a: Ditto|Ditto, L80|300/300')
        fold('|-transform|p1a: Ditto|p2a: Gengar')               # copies the target's CURRENT types (Normal now)
        self.assertIs(t.is_ghost('p1'), False)
        fold('|switch|p2a: Dusclops|Dusclops, L80|100/100')
        self.assertIs(t.is_ghost('p2'), True)                     # arrival clears the overlay
        fold('|-transform|p1a: Ditto|p2a: Dusclops')
        self.assertIs(t.is_ghost('p1'), True)
        fold('|switch|p1a: Ditto|Ditto, L80|300/300')
        self.assertIs(t.is_ghost('p1'), False)                    # leaving ends the copy

    def test_the_target_rule(self):
        from pokezero.own_moves import pressure_targets_foe
        self.assertEqual([pressure_targets_foe('curse', g) for g in (True, False, None)], [True, False, None])
        self.assertEqual([pressure_targets_foe(m, None) for m in ('tackle', 'recover', 'ingrain')], [True, False, False])


class OwnLedgerTests(unittest.TestCase):
    """pokezero.own_moves and own_pp_carry on the same histories: each charge follows the declaration."""

    def test_each_case_both_revisions_and_the_carry_agrees(self):
        for name, actor, body, foe, leave, want in OWN_CASES:
            lines, final = scenario(actor, body, foe=foe, leave=leave)
            for index, revision in enumerate((APRIL, DECEMBER)):
                with self.subTest(case=name, revision=revision[:8]):
                    got = own(lines, final, revision)
                    for (who, move), values in want.items():
                        self.assertEqual(pp(got, who, move), values[index], (who, move))
                    rows = carry(lines, final, revision)
                    for (member, _), row in zip(TEAM, rows):
                        s = got[member.casefold()]
                        self.assertEqual(s.reason, '')
                        self.assertEqual(list(s.pp) + [0] * (4 - len(s.pp)), row, member)

    def test_an_undecidable_ghost_status_refuses_only_that_member(self):
        # A Transform copied from a foe whose switch line names no species (a blank details field): the copy's Ghost
        # status is unknown, so the copied Curse into the announced Pressure refuses that member's ledger
        # (CURSE_TARGET_UNAVAILABLE) instead of guessing; a copied self-targeted move still pays 1.
        from pokezero.own_moves import OwnMoveHistory, CURSE_TARGET_UNAVAILABLE
        for move, want in (('Curse', CURSE_TARGET_UNAVAILABLE), ('Rest', {'curse': 5, 'shadowball': 5, 'rest': 4, 'sleeptalk': 5})):
            with self.subTest(move=move):
                h = OwnMoveHistory(pressure_species=PRESSURE_SPECIES, simulator_revision=DECEMBER)
                h._reset('p1', tuple(sorted(n.casefold() for n, _ in TEAM)))
                lines = ('|start', '|switch|p1a: Ditto|Ditto, L80|300/300', '|switch|p2a: Absol||100/100',
                         line(request('Ditto', rqid=1)), '|-ability|p2a: Absol|Pressure', '|-transform|p1a: Ditto|p2a: Absol',
                         line(request('Ditto', rqid=2, copied=True)), f'|move|p1a: Ditto|{move}|p2a: Absol')
                h._update_pp(lines)
                self.assertIsNone(h.types.is_ghost('p1'))
                self.assertEqual(h.ledger['ditto'], want)
                self.assertEqual(h.pp_reason, '')

    def _transform_lines(self, donor, body):
        return (START + (line(request('Snorlax', rqid=1)), f'|switch|p2a: {donor}|{donor}, L80|100/100',
                         '|switch|p1a: Ditto|Ditto, L80|300/300', '|turn|2', line(request('Ditto', rqid=2)),
                         f'|move|p1a: Ditto|Transform|p2a: {donor}', f'|-transform|p1a: Ditto|p2a: {donor}', '|turn|3',
                         line(request('Ditto', rqid=3, copied=True))) + tuple(body))

    def test_transformed_user_charges_the_copied_ledger_not_the_original(self):
        """Ditto transforms into a Pressure foe (Transform paid 2: 16 -> 14, the base the -transform line saves), then
        uses its COPIED Curse: into a Ghost donor's copy (Dusclops) 2, into a non-Ghost donor's copy (Absol) 1. The
        copied ledger changes; the original (base) does not. White-box on OwnMoveHistory: the next request overwrites the
        copied ledger, so no public output shows it."""
        from pokezero.own_moves import OwnMoveHistory
        for donor, cost in (('Dusclops', 2), ('Absol', 1)):
            for called in (False, True):
                with self.subTest(donor=donor, sleep_talk=called):
                    body = (('|move|p1a: Ditto|Sleep Talk|p1a: Ditto', f'|move|p1a: Ditto|Curse|p2a: {donor}|[from]Sleep Talk')
                            if called else (f'|move|p1a: Ditto|Curse|p2a: {donor}',))
                    h = OwnMoveHistory(pressure_species=PRESSURE_SPECIES, simulator_revision=DECEMBER)
                    h._reset('p1', tuple(sorted(n.casefold() for n, _ in TEAM)))
                    h._update_pp(self._transform_lines(donor, body))
                    self.assertEqual(h.base['ditto'], {'transform': 14})
                    if called:   # Sleep Talk 1, plus Pressure's extra for a foe-targeted (Ghost) Curse at December
                        self.assertEqual(h.ledger['ditto'], {'curse': 5, 'shadowball': 5, 'rest': 5, 'sleeptalk': 5 - 1 - (cost - 1)})
                    else:
                        self.assertEqual(h.ledger['ditto'], {'curse': 5 - cost, 'shadowball': 5, 'rest': 5, 'sleeptalk': 5})

    def test_transformed_user_base_is_restored_and_the_carry_agrees(self):
        lines = self._transform_lines('Dusclops', ('|move|p1a: Ditto|Curse|p2a: Dusclops',))
        current = request('Ditto', rqid=4, copied=True)
        result, base = carry(lines, current, DECEMBER, transform_base=True)
        self.assertEqual(base[3], [('transform', 14)])                 # the original ledger: untouched by the copied Curse
        self.assertEqual(result[3], [5, 5, 5, 5])                      # the copied slots as the latest request shows them
        got = own(lines, current, DECEMBER)
        self.assertEqual(pp(got, 'ditto', 'transform'), 14)
        left = lines + (line(current), '|move|p2a: Dusclops|Roar|p1a: Ditto', '|drag|p1a: Starmie|Starmie, L80|300/300')
        final = request('Starmie', rqid=5)
        got = own(left, final, DECEMBER)
        self.assertEqual(pp(got, 'ditto', 'transform'), 14)
        self.assertEqual(carry(left, final, DECEMBER)[3], [14, 0, 0, 0])


@unittest.skipUnless(HAS_JAX, 'gpu_engine.constructor_worlds imports JAX')
class ConstructorWorldsTests(unittest.TestCase):
    """gpu_engine.constructor_worlds: line_facts records each owner declaration's Ghost status; fill_peer_pressure's
    target rule reads it, never the static foe_targeted row; copied charges follow the copy's types."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import constructor_worlds as cw
        cls.cw = cw

    def test_line_facts_record_the_status_at_each_declaration(self):
        lines = ['|switch|p1a: Kecleon|Kecleon, L80|300/300', '|switch|p2a: Absol|Absol, L80|100/100', '|turn|1',
                 '|move|p1a: Kecleon|Curse|p1a: Kecleon',
                 '|-start|p1a: Kecleon|typechange|Ghost|[from] ability: Color Change',
                 '|move|p1a: Kecleon|Curse|p2a: Absol',
                 '|-start|p1a: Kecleon|typechange|Normal|[from] ability: Color Change',   # the FINAL type: Normal
                 '|move|p1a: Kecleon|Sleep Talk|p1a: Kecleon', '|move|p1a: Kecleon|Curse|p1a: Kecleon|[from]Sleep Talk',
                 '|switch|p1a: Gengar|Gengar, L80|300/300', '|move|p1a: Gengar|Curse|p2a: Absol',
                 '|move|p1a: Gengar|Sleep Talk|p1a: Gengar', '|move|p1a: Gengar|Curse|p2a: Absol|[from]Sleep Talk', '|turn|2']
        facts = self.cw.line_facts(lines, 0)
        self.assertEqual([m[:2] for m in facts.owner_moves],
                         [('kecleon', 'curse'), ('kecleon', 'curse'), ('kecleon', 'sleeptalk'), ('gengar', 'curse'), ('gengar', 'sleeptalk')])
        self.assertEqual(facts.owner_move_user_ghost, (False, True, False, True, True))
        self.assertEqual([c[:2] for c in facts.owner_calls], [('kecleon', 'curse'), ('gengar', 'curse')])
        self.assertEqual(facts.owner_call_user_ghost, (False, True))

    def test_the_target_rule_never_reads_the_static_curse_row(self):
        cw = self.cw
        tables = NS(foe_targeted=(False, True, False))     # engine ids: 0 curse (static: non-Ghost form), 1 tackle, 2 recover
        self.assertIs(cw._declared_foe_target(tables, 0, 'curse', (True,), 0, 't'), True)    # historical Ghost Curse kept
        self.assertIs(cw._declared_foe_target(tables, 0, 'curse', (False,), 0, 't'), False)
        self.assertIs(cw._declared_foe_target(tables, 1, 'tackle', (), 0, 't'), True)
        self.assertIs(cw._declared_foe_target(tables, 2, 'recover', (True,), 0, 't'), False)
        for ghosts in ((), (None,)):   # legacy LineFacts without the status, or a status the lines do not give
            with self.subTest(ghosts=ghosts):
                with self.assertRaises(cw.CurseTargetUnavailable):
                    cw._declared_foe_target(tables, 0, 'curse', ghosts, 0, 't')
        self.assertIn((cw.CurseTargetUnavailable, cw.CURSE_TARGET_UNAVAILABLE), cw.COMPLETION_REFUSALS)
        self.assertEqual(cw._completion_kind(cw.CurseTargetUnavailable('x')), 'CURSE_TARGET_UNAVAILABLE')

    def _transform(self, donor, body, owner_line_pressure=True):
        head = ['|switch|p1a: Ditto|Ditto, L80|300/300', f'|switch|p2a: {donor}|{donor}, L80|100/100', '|turn|1']
        if owner_line_pressure:head.append(f'|-ability|p2a: {donor}|Pressure')
        head += [f'|move|p1a: Ditto|Transform|p2a: {donor}', f'|-transform|p1a: Ditto|p2a: {donor}', '|turn|2']
        return self.cw.line_facts(head + list(body), 0)

    def test_transformed_user_copied_ledger_follows_the_copy(self):
        cw = self.cw
        for donor, ghost in (('Dusclops', True), ('Absol', False)):
            with self.subTest(donor=donor):
                facts = self._transform(donor, [f'|move|p1a: Ditto|Curse|p2a: {donor}'])
                self.assertEqual(facts.transform[0].copied_uses, (('curse', 2 if ghost else 1),))
                self.assertFalse(facts.transform[0].undecided_curse)
                # The original (base) ledger is not in the copied facts: only the pre-Transform declaration is an owner move.
                self.assertEqual([m[1] for m in facts.owner_moves], ['transform'])
                called = self._transform(donor, ['|move|p1a: Ditto|Sleep Talk|p1a: Ditto',
                                                 f'|move|p1a: Ditto|Curse|p2a: {donor}|[from]Sleep Talk'])
                self.assertEqual(called.transform[0].copied_uses, (('sleeptalk', 1),))
                self.assertEqual(called.transform[0].pressured_calls, ((('sleeptalk', 1),) if ghost else ()))
                for revision, extra in ((APRIL, 0), (DECEMBER, 1 if ghost else 0)):
                    self.assertEqual(cw.copied_charges(called.transform[0], revision)['sleeptalk'], 1 + extra)
        # Copied types then a typechange: the declaration reads the later type.
        facts = self._transform('Dusclops', ['|-start|p1a: Ditto|typechange|Normal', '|move|p1a: Ditto|Curse|p2a: Dusclops'])
        self.assertEqual(facts.transform[0].copied_uses, (('curse', 1),))

    def test_traced_pressure_and_an_undecided_copy(self):
        cw = self.cw
        lines = ['|switch|p1a: Dusclops|Dusclops, L80|300/300', '|switch|p2a: Porygon2|Porygon2, L80|100/100',
                 '|-ability|p2a: Porygon2|Pressure|[from] ability: Trace|[of] p1a: Dusclops',
                 '|move|p1a: Dusclops|Curse|p2a: Porygon2', '|turn|2']
        facts = cw.line_facts(lines, 0)
        self.assertEqual(facts.owner_moves, (('dusclops', 'curse', 'porygon2', True, True),))
        self.assertEqual(facts.owner_move_user_ghost, (True,))
        fact = cw.TransformFacts('absol', (('curse', 1),), (), undecided_curse=True)
        with self.assertRaises(cw.CurseTargetUnavailable):
            cw.copied_charges(fact, DECEMBER)
        self.assertEqual(cw.copied_charges(cw.TransformFacts('absol', (('curse', 1),)), None), {'curse': 1})


@unittest.skipUnless(HAS_JAX, 'requires isolated JAX')
class PublicMovesLedgerTests(unittest.TestCase):
    """gpu_engine.public_moves.record_move: the device public PP ledger.

    The catalog is compiled over this class's own set source and dex: the shared fixture of
    tests/test_gpu_engine_public_moves.py has no Curse in its dex or sets and no Gengar or Kecleon species, so its
    catalog's move namespace and species rows cannot express these cases (compile_moves' namespace is the dex moves plus
    the source's set moves plus the callers, public_moves.py:215-217). Its dex rows and vocabulary are reused.

    Every per-row input is passed as a [B] array (B = 1), the shapes both production callers pass:
    public_context.consume passes move_id=data[:, 1], caller=data[:, 2], has_from=data[:, 3] == 1 and the [B]
    user_is_ghost of declared_user_ghost; public_belief_refresh.record_move broadcasts move_id and caller to (batch,)."""

    @classmethod
    def setUpClass(cls):
        import dataclasses
        import jax.numpy as j
        import test_gpu_engine_public_moves as fixture
        from gpu_engine import public_moves as p, public_belief as b, public_mon_state as m
        from pokezero.dex import ShowdownDex
        from pokezero.randbat import (Gen3RandbatSource, Gen3RandbatSpeciesUniverse, Gen3RandbatVariant,
                                      RandbatSourceMetadata)
        fixture.PublicMovesTests.setUpClass()
        f = fixture.PublicMovesTests

        def universe(species, moves, ability):
            return Gen3RandbatSpeciesUniverse(species, 80, (Gen3RandbatVariant(
                f'{species.lower()}-0', 'fixture', species, 'fixture', 80, moves, ability, 'Leftovers'),))
        # Snorlax and Gengar: no type-changing ability or move (their species typing decides the fallback); Kecleon:
        # Color Change (type-mutable); Absol: the Pressure holder.
        source = Gen3RandbatSource(RandbatSourceMetadata('gen3randombattle', 3, None, None, None, 'pressure-curse-fixture'), {
            'snorlax': universe('Snorlax', ('Curse', 'Sleep Talk', 'Rest', 'Body Slam'), 'Immunity'),
            'gengar': universe('Gengar', ('Curse', 'Sleep Talk', 'Shadow Ball', 'Rest'), 'Levitate'),
            'kecleon': universe('Kecleon', ('Curse', 'Shadow Ball', 'Sleep Talk', 'Body Slam'), 'Color Change'),
            'absol': universe('Absol', ('Shadow Ball', 'Rest', 'Protect', 'Body Slam'), 'Pressure')})
        moves = dict(f.dex.moves)
        for key, name, pp_ in (('curse', 'Curse', 10), ('tackle', 'Tackle', 35)):
            moves[key] = dataclasses.replace(moves['rest'], id=key, name=name, pp=pp_)
        dex = ShowdownDex(moves, {}, {})
        host = b.compile_source(source)
        cls.j, cls.p, cls.b, cls.m, cls.host = j, p, b, m, host
        cls.catalogs = {r: p.compile_moves(host, dex, f.vocab, simulator_revision=r) for r in (APRIL, DECEMBER)}

    def test_the_fixture_names_every_move_and_species_it_uses(self):
        for revision, catalog in self.catalogs.items():
            for move in ('curse', 'sleeptalk', 'tackle'):
                self.assertGreater(catalog.move_id(move), 0, (revision[:8], move))
        for species in ('Snorlax', 'Gengar', 'Kecleon', 'Absol'):
            self.assertGreater(self.host.species_id(species), 0, species)

    def initial(self, tables, actor, foe='Absol'):
        j, p, b, m = self.j, self.p, self.b, self.m
        mons = m.initialize(1)
        for side, species in [(0, actor), (1, foe)]:
            mons, admitted = m.arrive(mons, side=side, slot=0, encounter=1, species=10 + side,
                source_species=self.host.species_id(species), level=80, gender=0,
                hp_numerator=100, hp_denominator=100, status=m.NONE)
            self.assertTrue(bool(admitted.all()))
        species = j.zeros((1, 2, 6), j.int32).at[:, 0, 0].set(self.host.species_id(foe)).at[:, 1, 0].set(
            self.host.species_id(actor))
        beliefs, moves = b.initialize(species, self.host.device), p.initialize(1, tables)
        for side in [0, 1]:
            moves, _ = p.arrive(moves, tables, side=side)
        return moves, beliefs, mons

    def use(self, revision, actor, steps):
        """Fold `steps` ((move, caller, pressure, user_is_ghost or None, transformed), ...) for side 0; returns
        (admitted list, charge list, {move: uses})."""
        catalog = self.catalogs[revision]; tables = catalog.device; j = self.j
        state, beliefs, mons = self.initial(tables, actor)
        admitted, charges = [], []
        for move, caller, pressure, ghost, transformed in steps:
            extra = {} if ghost is None else {'user_is_ghost': j.asarray([ghost])}
            # [B] per-row inputs, as public_context.consume passes them (data[:, 1], data[:, 2], data[:, 3] == 1).
            result = self.p.record_move(state, beliefs, mons, tables, self.host.device, side=0, slot=0, encounter=1,
                move_id=j.asarray([catalog.move_id(move)], j.int32), caller=j.asarray([caller], j.int32),
                has_from=j.asarray([caller != self.p.NONE]),
                transformed=j.asarray([transformed]), opposing_pressure=j.asarray([pressure]), wire_target_side=-1, **extra)
            admitted.append(bool(result.admitted[0])); charges.append(int(result.charge[0]))
            if admitted[-1]:
                state, beliefs = result.state, result.beliefs
        ids = state.move_ids[0, 0, 0].tolist(); uses = state.uses[0, 0, 0].tolist()
        names = {catalog.move_id(n): n for n in ('curse', 'sleeptalk', 'tackle')}
        return admitted, charges, {names[i]: u for i, u in zip(ids, uses) if i in names}

    def test_catalog_rows(self):
        for revision, catalog in self.catalogs.items():
            t = catalog.device
            self.assertEqual([i for i, v in enumerate(t.curse.tolist()) if v], [catalog.move_id('curse')])
            self.assertFalse(bool(t.foe_targeted[catalog.move_id('curse')]))       # the static row: non-Ghost form
            self.assertTrue(bool(t.ghost_species[self.host.species_id('Gengar')]))
            self.assertFalse(bool(t.ghost_species[self.host.species_id('Snorlax')]))
            self.assertTrue(bool(t.type_mutable_species[0]))                         # unknown species: undecidable

    def test_direct_curse(self):
        N = self.p.NONE
        for revision in (APRIL, DECEMBER):
            with self.subTest(revision=revision[:8]):
                # non-Ghost (explicit), Ghost (explicit), a type change to Ghost before the use, from Ghost to Normal
                self.assertEqual(self.use(revision, 'Snorlax', [('curse', N, True, False, False)])[1], [1])
                self.assertEqual(self.use(revision, 'Gengar', [('curse', N, True, True, False)])[1], [2])
                self.assertEqual(self.use(revision, 'Snorlax', [('curse', N, True, True, False)])[1], [2])
                self.assertEqual(self.use(revision, 'Gengar', [('curse', N, True, False, False)])[1], [1])
                # traced Pressure reaches the ledger as opposing_pressure (public_abilities.move_context's running
                # ability); without Pressure a Ghost Curse costs 1
                self.assertEqual(self.use(revision, 'Gengar', [('curse', N, False, True, False)])[1], [1])
                # the charge follows each declaration, not a final type: Normal then Ghost on one ledger
                admitted, charges, uses = self.use(revision, 'Snorlax', [('curse', N, True, False, False),
                                                                         ('curse', N, True, True, False)])
                self.assertEqual((admitted, charges, uses['curse']), ([True, True], [1, 2], 3))

    def test_species_fallback_and_the_named_refusal(self):
        N = self.p.NONE
        t = self.catalogs[DECEMBER].device
        gengar, snorlax = self.host.species_id('Gengar'), self.host.species_id('Snorlax')
        if not bool(t.type_mutable_species[gengar]):
            self.assertEqual(self.use(DECEMBER, 'Gengar', [('curse', N, True, None, False)])[1], [2])
        if not bool(t.type_mutable_species[snorlax]):
            self.assertEqual(self.use(DECEMBER, 'Snorlax', [('curse', N, True, None, False)])[1], [1])
        kecleon = self.host.species_id('Kecleon')
        if not kecleon:
            self.skipTest('Kecleon is outside the fixture source')
        self.assertTrue(bool(t.type_mutable_species[kecleon]))   # Color Change
        self.assertEqual(self.p.CURSE_TARGET_UNDECIDED, 'PUBLIC_PP_CURSE_TARGET_UNDECIDED')
        admitted, charges, _ = self.use(DECEMBER, 'Kecleon', [('curse', N, True, None, False)])
        self.assertEqual((admitted, charges), ([False], [0]))    # refused, never charged by a guess
        self.assertEqual(self.use(DECEMBER, 'Kecleon', [('curse', N, False, None, False)])[0], [True])   # no Pressure: decided
        self.assertEqual(self.use(DECEMBER, 'Kecleon', [('curse', N, True, True, False)])[1], [2])        # the caller's status

    def test_sleep_talk_called_curse(self):
        N, S = self.p.NONE, self.p.SLEEP_TALK
        for revision, extra in ((APRIL, 0), (DECEMBER, 1)):
            for ghost in (False, True):
                with self.subTest(revision=revision[:8], ghost=ghost):
                    admitted, charges, uses = self.use(revision, 'Gengar' if ghost else 'Snorlax',
                        [('sleeptalk', N, True, ghost, False), ('curse', S, True, ghost, False)])
                    self.assertEqual(admitted, [True, True])
                    self.assertEqual(uses['sleeptalk'], 1 + (extra if ghost else 0))
                    self.assertEqual(uses['curse'], 0)                                # the called slot pays nothing

    def test_transformed_user_never_charges_this_ledger(self):
        # The copied slots are the device hook's ledger (engine_device_public_hooks); the real set here is untouched.
        N = self.p.NONE
        admitted, charges, uses = self.use(DECEMBER, 'Snorlax', [('curse', N, True, True, True)])
        self.assertEqual((admitted, charges, uses), ([True], [0], {}))


@unittest.skipUnless(HAS_JAX, 'requires isolated JAX')
class SharedTableAgreementTests(unittest.TestCase):
    """The four consumers' Pressure target and gpu_engine.pressure.cost on one table: (move, user Ghost?, foe Pressure?)
    -> PP charged by the declaration. Moves are drawn from where belief._NEVER_PRESSURED_POOL_MOVES and
    pressure.NON_FOE_MOVES agree (see ReconciliationTests for where they do not)."""

    NAMES = ('_none', 'tackle', 'recover', 'ingrain', 'sleeptalk', 'curse')
    CASES = tuple((move, ghost, pressure, 1 + int(pressure and (ghost if move == 'curse' else move == 'tackle')))
                  for move in NAMES[1:] for ghost in (False, True) for pressure in (False, True))

    def test_agreement(self):
        import jax.numpy as j
        from gpu_engine import pressure, public_moves, constructor_worlds as cw
        from pokezero.belief import _NEVER_PRESSURED_POOL_MOVES
        from pokezero.own_moves import pressure_targets_foe
        table = pressure.from_metadata({'vocabulary': {'moves': list(self.NAMES), 'abilities': ['_none', 'pressure'],
                                                       'types': ['_none', 'normal', 'ghost']}})
        static = [bool(n) and n != '_none' and n not in _NEVER_PRESSURED_POOL_MOVES for n in self.NAMES]
        tables = NS(foe_targeted=j.asarray(static), curse=j.asarray([n == 'curse' for n in self.NAMES]),
                    ghost_species=None, type_mutable_species=None)
        for move, ghost, foe_pressure, want in self.CASES:
            with self.subTest(move=move, ghost=ghost, pressure=foe_pressure):
                mid = self.NAMES.index(move)
                engine = int(pressure.cost(table, j.asarray([mid]), j.asarray([[2 if ghost else 1, 0]]),
                                           j.asarray([1 if foe_pressure else 0]), j.asarray([100]))[0])
                target, undecided = public_moves._pressure_target(tables, None, None, None, None, j.asarray([mid]),
                                                                  j.asarray([ghost]))
                device = 1 + int(foe_pressure and bool(target[0]))
                self.assertFalse(bool(undecided[0]))
                own_rule = 1 + int(foe_pressure and pressure_targets_foe(move, ghost))   # own_moves and own_pp_carry
                constructor = 1 + int(foe_pressure and cw._declared_foe_target(NS(foe_targeted=static), mid, move, (ghost,), 0, 't'))
                self.assertEqual((engine, device, own_rule, constructor), (want,) * 4)


class ReconciliationTests(unittest.TestCase):
    """belief._NEVER_PRESSURED_POOL_MOVES (the consumers' admitted self-target set, outside this batch's files) against
    pressure.NON_FOE_MOVES (the full pinned Gen 3 self/ally set, oracle-checked by tests/test_gpu_engine_pressure.py:98).
    Curse is dynamic in both. The consumer side is the incomplete one (RESULT.md item 3)."""

    MISSING_FROM_THE_CONSUMER_SET = frozenset("""
    acidarmor amnesia assist barrier bide camouflage charge conversion cosmicpower defensecurl detect doubleteam
    focusenergy followme growth grudge harden helpinghand howl imprison irondefense lightscreen magiccoat meditate
    metronome minimize mirrormove mist naturepower recycle reflect safeguard sharpen snatch splash stockpile swallow
    teleport withdraw
    """.split())

    def _sets(self):
        import ast
        from pathlib import Path
        from pokezero.belief import _NEVER_PRESSURED_POOL_MOVES
        source = (Path(__file__).resolve().parents[1] / 'gpu_engine' / 'pressure.py').read_text(encoding='utf-8')
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'NON_FOE_MOVES' for t in n.targets))
        return set(_NEVER_PRESSURED_POOL_MOVES), set(node.value.args[0].func.value.value.split())

    def test_the_engine_set_lacks_only_curse(self):
        never, non_foe = self._sets()
        self.assertEqual(never - non_foe, {'curse'})
        self.assertEqual(len(self.MISSING_FROM_THE_CONSUMER_SET), 39)
        self.assertLessEqual(self.MISSING_FROM_THE_CONSUMER_SET, non_foe)
        # Today exactly these 39 are missing from the consumer set; after belief.py is reconciled, none.
        self.assertLessEqual(non_foe - never, self.MISSING_FROM_THE_CONSUMER_SET)

    def test_the_consumer_set_is_the_full_gen3_rule(self):
        """Since wave-1 integration part C, src/pokezero/belief.py's _NEVER_PRESSURED_POOL_MOVES holds the 39 (the full
        Gen 3 self/ally rule plus Curse's non-Ghost form); this was an expected failure until then."""
        never, non_foe = self._sets()
        self.assertEqual(never - {'curse'}, non_foe)


if __name__ == '__main__':
    unittest.main()
