"""The A2 source guard v2 (registered design R/SOURCE-GUARD-DESIGN.md) on synthetic inputs, through the diagnostic
harness: a passing branch, and the checker's own refusals (missing template, drift, unknown signature, uncovered
token, an omitted key, a duplicated key, a reader mismatch, the identity-expansion check). Standard library only: the
readers here are small stubs; the qualification prerequisites (the mutation suite and the historical negatives against
the real readers) are a separate module."""
import copy
import json
import unittest
from types import SimpleNamespace

from gpu_engine import a2_source_guard as G
from gpu_engine import a2_source_guard_branches as B
from gpu_engine import a2_source_guard_diagnostic as D


def sig(token, *, target='normal', pp=15, classes=None, dynamic=0, unresolved=()):
    classes = classes if classes is not None else (['pressure:target', 'plain'] if target == 'normal' else [f'pressure:none({target})'])
    return {'kind': 'move', 'id': token, 'sha256': f'sig-{token}', 'facts': {'pp': pp, 'target': target, 'flags': {}},
            'classes': classes, 'dynamic_calls': dynamic, 'unresolved': list(unresolved), 'calls': [], 'dependency_calls': []}


MOVES = {'bodyslam': ('Body Slam', 15), 'surf': ('Surf', 15), 'icebeam': ('Ice Beam', 10), 'rest': ('Rest', 10),
         'tackle': ('Tackle', 35), 'growl': ('Growl', 40), 'leer': ('Leer', 30), 'scratch': ('Scratch', 35)}


def census(*rows):
    tokens = {'moves': {}, 'abilities': {}, 'items': {}}
    for token, (name, pp) in MOVES.items():
        target = 'normal'
        carriers = [r for r in rows if token in r['moves']]
        tokens['moves'][token] = {'rows': len(carriers), 'name': name, 'species': sorted({r['species'] for r in carriers}),
                                  'signature': sig(token, target=target, pp=pp)}
    for ability in sorted({r['ability'] for r in rows}):
        tokens['abilities'][ability] = {'rows': 1, 'signature': {'kind': 'ability', 'id': ability, 'sha256': f'sig-a-{ability}',
                                                                 'unresolved': [], 'dynamic_calls': 0}}
    tokens['moves']['struggle'] = {'rows': 0, 'name': 'Struggle', 'signature': sig('struggle', pp=1)}
    return {'source_hash': 'synthetic', 'rows': list(rows), 'tokens': tokens}


def row(species, index, moves, ability):
    return {'species': species, 'display': species.capitalize(), 'index': index, 'variant_id': f'{species}-{index}',
            'level': 80, 'moves': list(moves), 'ability': ability, 'item': 'leftovers', 'types': ['Normal'],
            'positive_contexts': 16}


ROWS = (row('zapdos', 0, ('surf', 'icebeam', 'rest', 'bodyslam'), 'pressure'),
        row('snorlax', 0, ('bodyslam', 'rest', 'surf', 'icebeam'), 'thickfat'))


def allowlist(c, *, drop=(), refuse=()):
    entries = []
    for group, kind in (('moves', 'move'), ('abilities', 'ability')):
        for token, entry in c['tokens'][group].items():
            if token in drop:
                continue
            branches = ['MOVE_COST_TARGET'] if kind == 'move' else []
            e = {'kind': kind, 'id': token, 'signature_sha256': entry['signature']['sha256'],
                 'verdict': 'REFUSED' if token in refuse else 'SUPPORTED', 'branches': [] if token in refuse else branches,
                 'reason': 'synthetic', 'cites': []}
            if token in refuse:
                e['refusal'] = f'REFUSE_{token.upper()}'
            entries.append(e)
    return {'schema': 'pokezero.a2.source_guard_allowlist.v1', 'entries': entries}


IMPOSSIBLE = {'schema': 'pokezero.a2.source_guard_impossible.v1', 'entries': []}


def foe_template(holder=True):
    """A recorded-shaped template of PRESSURE_FOE_HOLDER / _NONHOLDER: our Ours uses Body Slam into the foe and faints."""
    team = [('Ours', ['bodyslam', 'tackle', 'growl', 'leer'])] + [(f'Filler{i}', ['tackle', 'growl', 'leer', 'scratch']) for i in range(1, 6)]
    foe = ('Zapdos', 'pressure') if holder else ('Snorlax', 'thickfat')

    def request(rqid, active_pp, force=False):
        rows = [{'ident': f'p1: {n}', 'details': f'{n}, L80', 'condition': '0 fnt' if force and n == 'Ours' else '100/100',
                 'active': n == 'Ours', 'moves': list(m), 'baseAbility': 'keeneye', 'item': 'leftovers'} for n, m in team]
        out = {'rqid': rqid, 'side': {'id': 'p1', 'name': 'Us', 'pokemon': rows}}
        if force:
            out['forceSwitch'] = [True]
        else:
            out['active'] = [{'moves': [{'move': MOVES[m][0], 'id': m, 'pp': active_pp.get(m, MOVES[m][1] * 8 // 5),
                                         'maxpp': MOVES[m][1] * 8 // 5, 'target': 'normal', 'disabled': False}
                                        for m in team[0][1]]}]
        return out
    charge = 2 if holder else 1
    r1, r2 = request(1, {}), request(2, {}, force=True)
    lines = ['|start', '|switch|p1a: Ours|Ours, L80|100/100', f'|switch|p2a: Foe|{foe[0]}, L80|100/100', '|turn|1',
             '|request|' + json.dumps(r1, sort_keys=True), '|move|p1a: Ours|Body Slam|p2a: Foe', '|-damage|p2a: Foe|50/100',
             '|-damage|p1a: Ours|0 fnt', '|faint|p1a: Ours', '|request|' + json.dumps(r2, sort_keys=True)]

    def truth(spent):
        out = {}
        for n, moves in team:
            out[n] = {m: [MOVES[m][1] * 8 // 5 - (spent if (n == 'Ours' and m == 'bodyslam') else 0), MOVES[m][1] * 8 // 5]
                      for m in moves}
        return out
    roles = {'OURS': {'side': 'p1', 'nickname': 'Ours', 'species': 'Ours', 'moves': team[0][1], 'ability': 'keeneye', 'item': 'leftovers'},
             'FOE': {'side': 'p2', 'nickname': 'Foe', 'species': foe[0], 'moves': ['surf'], 'ability': foe[1], 'item': 'leftovers'},
             'MOVE': {'holder': 'OURS', 'slot': 0, 'name': 'Body Slam'}}
    for i, (n, m) in enumerate(team[1:], 1):
        roles[f'FILLER{i}'] = {'side': 'p1', 'nickname': n, 'species': n, 'moves': m, 'ability': 'keeneye', 'item': 'leftovers'}
    name = 'PRESSURE_FOE_HOLDER' if holder else 'PRESSURE_FOE_NONHOLDER'
    return {'branch': name, 'context': '-', 'roles': roles, 'lines': lines,
            'boundaries': [{'line': 4, 'request': r1, 'truth': truth(0)}, {'line': 9, 'request': r2, 'truth': truth(charge)}]}


def stub_reader(pressure=frozenset({'zapdos'}), *, omit=None, duplicate=False, wrong=False):
    """Last exact request snapshot, then one PP per own move line plus one into a foe species in `pressure`."""
    def reader(lines, request, maximum_pp):
        foe, ledger = None, {}
        for line in lines:
            p = line.split('|')
            if len(p) > 3 and p[1] in ('switch', 'drag') and p[2].startswith('p2a'):
                foe = G._id(p[3].split(',')[0])
            elif len(p) > 2 and p[1] == 'request':
                packet = json.loads(line[len('|request|'):])
                act = [r for r in packet['side']['pokemon'] if r.get('active')]
                moves = (packet.get('active') or [{}])[0].get('moves') or []
                if act and moves and all('pp' in m for m in moves):
                    ledger[act[0]['ident'].split(': ')[1].casefold()] = {m['id']: m['pp'] for m in moves}
            elif len(p) > 3 and p[1] == 'move' and p[2].startswith('p1a'):
                who = p[2].split(': ')[1].casefold()
                key = G._id(p[3])
                if who in ledger and key in ledger[who]:
                    ledger[who][key] -= 1 + (foe in pressure and not wrong)
        out = {}
        for r in request['side']['pokemon']:
            ident = r['ident'].split(': ')[1].casefold()
            if omit == ident:
                continue
            values = ledger.get(ident) or {m: maximum_pp(m) for m in r['moves']}
            out[ident] = (list(r['moves']) + (list(r['moves'][:1]) if duplicate and ident == 'ours' else []),
                          tuple(values[m] for m in r['moves']) + ((values[r['moves'][0]],) if duplicate and ident == 'ours' else ()))
        return out
    return reader


def table(*names):
    branches = tuple(B.BY_NAME[n] for n in names)
    return SimpleNamespace(BRANCHES=branches, fillers=B.fillers, template_name=B.template_name,
                           variant_key=B.variant_key, expected_keys=B.expected_keys, row_id=B.row_id)


def renamed(template, branch, context):
    out = copy.deepcopy(template)
    out.update(branch=branch, context=context)
    return out


TEMPLATES = {'PRESSURE_FOE_HOLDER': foe_template(True), 'PRESSURE_FOE_NONHOLDER': foe_template(False),
             'MOVE_COST_TARGET_PRESSURE': renamed(foe_template(True), 'MOVE_COST_TARGET', 'pressure'),
             'MOVE_COST_TARGET_PLAIN': renamed(foe_template(False), 'MOVE_COST_TARGET', 'plain')}


def guard(c=None, *, allow=None, templates=TEMPLATES, readers=None,
          names=('PRESSURE_FOE_HOLDER', 'PRESSURE_FOE_NONHOLDER', 'MOVE_COST_TARGET'),
          drift=None):
    c = c or census(*ROWS)
    readers = {'own_moves': stub_reader(), 'wire': stub_reader()} if readers is None else readers
    return D.run(c, allow or allowlist(c), IMPOSSIBLE, templates, readers, branches=table(*names), drift=drift)


class SourceGuardV2Tests(unittest.TestCase):
    def test_a_correct_reader_passes_with_exact_key_coverage(self):
        code, doc = guard()
        self.assertEqual((code, doc['refusals']), (G.PASS, []), json.dumps(doc, default=str)[:2000])
        self.assertFalse(doc['qualifying'])
        self.assertEqual(doc['keys']['expected'], doc['keys']['observed'])
        self.assertEqual(sorted(doc['readers_exercised']), ['own_moves', 'wire'])
        statuses = {(c['branch'], c['context']): c['status'] for c in doc['combinations']}
        self.assertEqual(statuses, {('PRESSURE_FOE_HOLDER', '-'): 'supported', ('PRESSURE_FOE_NONHOLDER', '-'): 'supported',
                                    ('MOVE_COST_TARGET', 'pressure'): 'supported', ('MOVE_COST_TARGET', 'plain'): 'supported'})

    def test_a_reader_that_misses_pressure_is_refused_by_branch(self):
        wrong = stub_reader(wrong=True)
        code, doc = guard(readers={'own_moves': wrong, 'wire': stub_reader()})
        self.assertEqual(code, G.REFUSE)
        self.assertIn('REFUSE_READER_MISMATCH_PRESSURE_FOE_HOLDER', doc['refusals'])
        self.assertNotIn('REFUSE_READER_MISMATCH_PRESSURE_FOE_NONHOLDER', doc['refusals'])

    def test_a_missing_template_refuses(self):
        code, doc = guard(templates={k: v for k, v in TEMPLATES.items() if k != 'PRESSURE_FOE_NONHOLDER'})
        self.assertIn('REFUSE_TEMPLATE_MISSING', doc['refusals'])

    def test_drift_refuses(self):
        def drift(template):
            raise RuntimeError('one byte differs')
        code, doc = guard(drift=drift)
        self.assertIn('REFUSE_TEMPLATE_DRIFT', doc['refusals'])

    def test_an_unknown_signature_refuses(self):
        c = census(*ROWS)
        code, doc = guard(c, allow=allowlist(c, drop=('icebeam',)))
        self.assertIn('REFUSE_UNKNOWN_SIGNATURE', doc['refusals'])

    def test_a_refused_signature_refuses_by_its_name(self):
        c = census(*ROWS)
        code, doc = guard(c, allow=allowlist(c, refuse=('icebeam',)))
        self.assertIn('REFUSE_ICEBEAM', doc['refusals'])

    def test_dynamic_calls_refuse_unless_audited(self):
        c = census(*ROWS)
        c['tokens']['moves']['surf']['signature']['dynamic_calls'] = 2
        code, doc = guard(c)
        self.assertIn('REFUSE_UNRESOLVED_DEPENDENCY', doc['refusals'])
        allow = allowlist(c)
        for e in allow['entries']:
            if e['id'] == 'surf':
                e['dependencies_audited'] = True
        code, doc = guard(c, allow=allow)
        self.assertNotIn('REFUSE_UNRESOLVED_DEPENDENCY', doc['refusals'])

    def test_a_supported_token_whose_branches_do_not_cover_its_rows_refuses(self):
        code, doc = guard()
        self.assertNotIn('REFUSE_UNCOVERED_TOKEN', doc['refusals'])
        c = census(*ROWS)
        allow = allowlist(c)
        for e in allow['entries']:
            if e['id'] == 'surf':
                e['branches'] = ['PRESSURE_FOE_HOLDER']      # a foe role: it never keys Surf's OWN use
        code, doc = guard(c, allow=allow)
        self.assertIn('REFUSE_UNCOVERED_TOKEN', doc['refusals'])

    def test_an_omitted_member_and_a_duplicated_key_refuse(self):
        code, doc = guard(readers={'own_moves': stub_reader(omit='filler3'), 'wire': stub_reader()})
        self.assertIn('REFUSE_KEYSET_MISSING', doc['refusals'])
        code, doc = guard(readers={'own_moves': stub_reader(duplicate=True), 'wire': stub_reader()})
        self.assertIn('REFUSE_KEYSET_EXTRA', doc['refusals'])

    def test_a_raising_reader_refuses_as_a_reader_error_not_a_mechanics_refusal(self):
        def broken(lines, request, maximum_pp):
            raise TypeError("OwnMoveHistory.__init__() missing 1 required keyword-only argument: 'pressure_species'")
        code, doc = guard(readers={'own_moves': broken, 'wire': stub_reader()})
        self.assertEqual(code, G.REFUSE)
        self.assertIn('REFUSE_READER_ERROR', doc['refusals'])
        self.assertFalse([r for r in doc['refusals'] if r.startswith('REFUSE_READER_MISMATCH')])
        errors = [e for c in doc['combinations'] for e in c.get('reader_errors', [])]
        self.assertTrue(errors and errors[0]['type'] == 'TypeError' and 'pressure_species' in errors[0]['message'])

    def test_an_absent_reader_refuses(self):
        code, doc = guard(readers={'own_moves': stub_reader()})
        self.assertIn('REFUSE_KEYSET_MISSING', doc['refusals'])
        self.assertIn('REFUSE_READER_COVERAGE', doc['refusals'])
        code, doc = guard(readers={})
        self.assertEqual(code, G.REFUSE)
        self.assertIn('REFUSE_READER_COVERAGE', doc['refusals'])

    def test_the_identity_expansion_must_reproduce_the_recording(self):
        broken = copy.deepcopy(TEMPLATES)
        broken['PRESSURE_FOE_HOLDER']['boundaries'][1]['truth']['Ours']['bodyslam'][1] = 99   # maxpp not the rule
        code, doc = guard(templates=broken)
        self.assertIn('REFUSE_EXPANSION_DRIFT', doc['refusals'])

    def test_expansion_substitutes_the_varying_role_only(self):
        c = census(*ROWS)
        rows = {B.row_id(r): r for r in c['rows']}
        unit = G.expand(TEMPLATES['PRESSURE_FOE_HOLDER'], (('FOE', 'zapdos#0', None),), rows, c,
                        lambda m: MOVES.get(m, (m,))[0])
        self.assertIn('|switch|p2a: Foe|Zapdos, L80|100/100', unit.lines)
        self.assertEqual(unit.boundaries[1]['truth']['Ours']['bodyslam'], [22, 24])

    def test_slot_wise_substitution_moves_the_charge_with_the_move(self):
        c = census(*ROWS)
        rows = {B.row_id(r): r for r in c['rows']}
        unit = G.expand(TEMPLATES['MOVE_COST_TARGET_PRESSURE'], (('OURS', 'zapdos#0', 'icebeam'),), rows, c,
                        lambda m: MOVES.get(m, (m,))[0])
        self.assertIn('|move|p1a: Ours|Ice Beam|p2a: Foe', unit.lines)
        self.assertEqual(unit.boundaries[1]['truth']['Ours'], {'surf': [24, 24], 'icebeam': [14, 16], 'rest': [16, 16],
                                                              'bodyslam': [24, 24]})

    def test_rock_head_recoil_units_are_registered_impossible(self):
        self.assertTrue(G.IMPOSSIBLE_PREDICATES['IMPOSSIBLE_RECOIL_UNDER_ROCK_HEAD']('INTERRUPT_RECOIL', [{'ability': 'rockhead'}], {}))
        self.assertFalse(G.IMPOSSIBLE_PREDICATES['IMPOSSIBLE_RECOIL_UNDER_ROCK_HEAD']('INTERRUPT_RECOIL', [{'ability': 'pressure'}], {}))

    def test_census_absence_is_reported_absent(self):
        c = census(row('snorlax', 0, ('bodyslam', 'rest', 'surf', 'icebeam'), 'thickfat'))
        code, doc = guard(c)
        statuses = {(x['branch'], x['context']): x['status'] for x in doc['combinations']}
        self.assertEqual(statuses[('PRESSURE_FOE_HOLDER', '-')], 'absent')
        self.assertEqual(statuses[('PRESSURE_FOE_NONHOLDER', '-')], 'supported')


if __name__ == '__main__':
    unittest.main()
