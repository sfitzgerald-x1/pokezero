"""Nightly: unit tests for the A2 source guard's live shared checks (allowlist verdicts, species uniformity,
registration and absent inventory, absence closures, registered impossibilities, census identity, prerequisites runner,
CLI entry point) and v3 reader/keyset comparison on synthetic battles.

Standard library only (no simulator, no real readers).
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gpu_engine import a2_source_census as C
from gpu_engine import a2_source_guard as G
from gpu_engine import a2_source_guard_branches as B
from gpu_engine import a2_source_guard_run as R


def sig(token, *, target='normal', pp=15, classes=None, dynamic=0, unresolved=()):
    classes = classes if classes is not None else (['pressure:target', 'plain'] if target == 'normal' else [f'pressure:none({target})'])
    return {'kind': 'move', 'id': token, 'sha256': f'sig-{token}', 'facts': {'pp': pp, 'target': target, 'flags': {}},
            'classes': classes, 'dynamic_calls': dynamic, 'unresolved': list(unresolved), 'calls': [], 'dependency_calls': []}


MOVES = {'bodyslam': ('Body Slam', 15), 'surf': ('Surf', 15), 'icebeam': ('Ice Beam', 10), 'rest': ('Rest', 10),
         'tackle': ('Tackle', 35), 'growl': ('Growl', 40), 'leer': ('Leer', 30), 'scratch': ('Scratch', 35)}


def census(*rows):
    tokens = {'moves': {}, 'abilities': {}, 'items': {}}
    for token, (name, pp) in MOVES.items():
        carriers = [r for r in rows if token in r['moves']]
        tokens['moves'][token] = {'rows': len(carriers), 'name': name, 'species': sorted({r['species'] for r in carriers}),
                                  'signature': sig(token, target='normal', pp=pp)}
    for ability in sorted({r['ability'] for r in rows}):
        tokens['abilities'][ability] = {'rows': sum(1 for r in rows if r['ability'] == ability),
                                        'signature': {'kind': 'ability', 'id': ability, 'sha256': f'sig-a-{ability}',
                                                      'unresolved': [], 'dynamic_calls': 0}}
    for item in sorted({r['item'] for r in rows if r.get('item')}):
        tokens['items'][item] = {'rows': sum(1 for r in rows if r.get('item') == item),
                                 'signature': {'kind': 'item', 'id': item, 'sha256': f'sig-i-{item}',
                                               'unresolved': [], 'dynamic_calls': 0}}
    tokens['moves']['struggle'] = {'rows': 0, 'name': 'Struggle', 'signature': sig('struggle', pp=1)}
    return {'source_hash': 'synthetic', 'rows': list(rows), 'tokens': tokens}


def row(species, index, moves, ability, item='leftovers', types=('Normal',)):
    return {'species': species, 'display': species.capitalize(), 'index': index, 'variant_id': f'{species}-{index}',
            'level': 80, 'moves': list(moves), 'ability': ability, 'item': item, 'types': list(types),
            'positive_contexts': 16}


ROWS = (row('zapdos', 0, ('surf', 'icebeam', 'rest', 'bodyslam'), 'pressure'),
        row('snorlax', 0, ('bodyslam', 'rest', 'surf', 'icebeam'), 'thickfat'))


def allowlist(c, *, drop=(), refuse=()):
    by_sig = {}
    entries = []
    for group, kind in (('moves', 'move'), ('abilities', 'ability'), ('items', 'item')):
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
            by_sig[e['signature_sha256']] = e
    return {'document': {'schema': 'pokezero.a2.source_guard_allowlist.v1', 'entries': entries},
            'by_signature': by_sig, 'sha256': G._sha(entries)}


def synthetic_v3_battle(holder=True):
    """A synthetic v3 simulator job, battle result, and rows_by_vid for PRESSURE_FOE_HOLDER / _NONHOLDER."""
    team = [('Ours', ['bodyslam', 'tackle', 'growl', 'leer'])] + [
        (f'Filler{i}', ['tackle', 'growl', 'leer', 'scratch']) for i in range(1, 6)
    ]
    foe = ('Zapdos', 'pressure') if holder else ('Snorlax', 'thickfat')
    rows_by_vid = {}
    sets_p1 = []
    bench = []
    for idx, (name, moves) in enumerate(team):
        vid = f'{name.lower()}-0'
        rows_by_vid[vid] = row(name.lower(), 0, moves, 'keeneye')
        sets_p1.append({'name': name, 'species': name, 'level': 80, 'ability': 'keeneye', 'item': 'leftovers',
                        'gender': 'N', 'moves': list(moves)})
        if idx > 0:
            bench.append({'side': 'p1', 'index': idx, 'variant_id': vid})
    foe_vid = f'{foe[0].lower()}-0'
    rows_by_vid[foe_vid] = row(foe[0].lower(), 0, ['surf'], foe[1])
    job = {'roles': {'OURS': {'side': 'p1', 'index': 0, 'variant_id': 'ours-0'},
                     'FOE': {'side': 'p2', 'index': 0, 'variant_id': foe_vid}},
           'bench': bench, 'move': 'bodyslam', 'call': None, 'move_holder': 'OURS', 'setup': 0, 'attempt': 0}

    def request(rqid, force=False):
        pokes = [{'ident': f'p1: {n}', 'details': f'{n}, L80', 'condition': '0 fnt' if force and n == 'Ours' else '100/100',
                  'active': n == 'Ours', 'moves': list(m), 'baseAbility': 'keeneye', 'item': 'leftovers'} for n, m in team]
        out = {'rqid': rqid, 'side': {'id': 'p1', 'name': 'Us', 'pokemon': pokes}}
        if force:
            out['forceSwitch'] = [True]
        else:
            out['active'] = [{'moves': [{'move': MOVES[m][0], 'id': m, 'pp': MOVES[m][1] * 8 // 5,
                                         'maxpp': MOVES[m][1] * 8 // 5, 'target': 'normal', 'disabled': False}
                                        for m in team[0][1]]}]
        return out

    def truth(spent):
        p1 = {}
        for n, moves in team:
            base = [[m, MOVES[m][1] * 8 // 5 - (spent if (n == 'Ours' and m == 'bodyslam') else 0), MOVES[m][1] * 8 // 5]
                    for m in moves]
            current = [[m, pp, top, False] for m, pp, top in base]
            p1[n] = {'base': base, 'current': current}
        return {'p1': p1}

    charge = 2 if holder else 1
    r1, r2 = request(1), request(2, force=True)
    lines = ['|start', '|switch|p1a: Ours|Ours, L80|100/100', f'|switch|p2a: Foe|{foe[0]}, L80|100/100', '|turn|1',
             '|request|' + json.dumps(r1, sort_keys=True), '|move|p1a: Ours|Body Slam|p2a: Foe', '|-damage|p2a: Foe|50/100',
             '|-damage|p1a: Ours|0 fnt', '|faint|p1a: Ours', '|request|' + json.dumps(r2, sort_keys=True)]
    trace = []
    for idx, _ in enumerate(lines):
        trace.append({'seq': len(trace), 'kind': 'line', 'at': idx})
        if idx == 4:
            trace.append({'seq': len(trace), 'kind': 'request', 'side': 'p1', 'boundary': 0})
        elif idx == 9:
            trace.append({'seq': len(trace), 'kind': 'request', 'side': 'p1', 'boundary': 1})
    result = {'sets': {'p1': sets_p1, 'p2': [{'name': 'Foe', 'species': foe[0], 'level': 80, 'ability': foe[1],
                                              'item': 'leftovers', 'gender': 'N', 'moves': ['surf']}]},
              'lines': lines, 'raw_lines': lines, 'errors': [], 'events': [], 'log': lines, 'choices': [],
              'seed': [1, 2, 3, 4], 'trace': trace, 'tweaks': {},
              'boundaries': [{'line': 4, 'raw_line': 4, 'at': 4, 'request': r1, 'truth': truth(0)},
                             {'line': 9, 'raw_line': 9, 'at': 9, 'request': r2, 'truth': truth(charge)}]}
    return job, result, rows_by_vid


def stub_reader(pressure=frozenset({'zapdos'}), *, omit=None, duplicate=False, extra_move=False, wrong=False):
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
            moves = list(r['moves'])
            pps = [values[m] for m in r['moves']]
            if duplicate and ident == 'ours':
                moves.append(moves[0])
                pps.append(pps[0])
            if extra_move and ident == 'ours':
                moves.append('surf')
                pps.append(24)
            out[ident] = (moves, tuple(pps))
        return out
    return reader


def _max_pp(key: str) -> int:
    return MOVES[key][1] * 8 // 5 if key in MOVES else 0


def _compare_v3(job, result, rows_by_vid, readers, *, holder=True):
    branch = 'PRESSURE_FOE_HOLDER' if holder else 'PRESSURE_FOE_NONHOLDER'
    unit = R.UnitIdentity(role='population', branch=branch, context='-', assignment=())
    expectation = R.derive_unit_expectation(unit, job, result, rows_by_vid)
    with mock.patch.object(R, '_ROWS', rows_by_vid), \
         mock.patch.object(R, '_READERS', readers), \
         mock.patch.object(R, '_MAXPP', _max_pp):
        receipt = R._compare_one((unit, job, result))
    return R.reconcile_unit_receipt(expectation, receipt)


class SourceGuardV3SharedChecksTests(unittest.TestCase):
    def test_a_correct_reader_passes_with_exact_key_coverage(self):
        readers = {'own_moves': stub_reader(), 'wire': stub_reader()}
        for holder in (True, False):
            job, result, rows_by_vid = synthetic_v3_battle(holder=holder)
            comp = _compare_v3(job, result, rows_by_vid, readers, holder=holder)
            self.assertEqual(sorted(comp['readers']), ['own_moves', 'wire'])
            self.assertEqual(comp['counts']['expected'], comp['counts']['observed'])
            self.assertGreater(comp['counts']['expected'], 0)
            for zero_field in ('missing', 'extra', 'duplicate', 'mismatches', 'roster', 'errors', 'effective', 'receipt_errors'):
                self.assertEqual(comp['counts'][zero_field], 0, f'holder={holder} {zero_field}: {comp}')

    def test_a_reader_that_misses_pressure_is_refused_by_branch(self):
        readers = {'own_moves': stub_reader(wrong=True), 'wire': stub_reader()}
        holder_job, holder_res, holder_rows = synthetic_v3_battle(holder=True)
        holder_comp = _compare_v3(holder_job, holder_res, holder_rows, readers, holder=True)
        self.assertEqual(holder_comp['counts']['mismatches'], 1)
        self.assertEqual(holder_comp['mismatches'][0]['reader'], 'own_moves')
        self.assertEqual((holder_comp['mismatches'][0]['expected'], holder_comp['mismatches'][0]['observed']), (22, 23))

        nonholder_job, nonholder_res, nonholder_rows = synthetic_v3_battle(holder=False)
        nonholder_comp = _compare_v3(nonholder_job, nonholder_res, nonholder_rows, readers, holder=False)
        self.assertEqual(nonholder_comp['counts']['mismatches'], 0)

    def test_an_unknown_signature_refuses(self):
        c = census(*ROWS)
        refusals, findings, _ = G.allowlist_verdicts(c, allowlist(c, drop=('icebeam',)), {b.name for b in B.BRANCHES})
        self.assertIn('REFUSE_UNKNOWN_SIGNATURE', refusals)
        self.assertTrue(any(f['id'] == 'icebeam' and f['refusal'] == 'REFUSE_UNKNOWN_SIGNATURE' for f in findings))

        # Unresolved token (signature is None) also refuses as unknown signature.
        c['tokens']['moves']['icebeam']['signature'] = None
        refusals2, _, _ = G.allowlist_verdicts(c, allowlist(census(*ROWS)), {b.name for b in B.BRANCHES})
        self.assertIn('REFUSE_UNKNOWN_SIGNATURE', refusals2)

    def test_a_refused_signature_refuses_by_its_name(self):
        c = census(*ROWS)
        refusals, findings, _ = G.allowlist_verdicts(c, allowlist(c, refuse=('icebeam',)), {b.name for b in B.BRANCHES})
        self.assertIn('REFUSE_ICEBEAM', refusals)
        self.assertTrue(any(f['id'] == 'icebeam' and f['refusal'] == 'REFUSE_ICEBEAM' for f in findings))

    def test_dynamic_calls_refuse_unless_audited(self):
        c = census(*ROWS)
        c['tokens']['moves']['surf']['signature']['dynamic_calls'] = 2
        allow = allowlist(c)
        refusals, _, _ = G.allowlist_verdicts(c, allow, {b.name for b in B.BRANCHES})
        self.assertIn('REFUSE_UNRESOLVED_DEPENDENCY', refusals)
        allow['by_signature'][c['tokens']['moves']['surf']['signature']['sha256']]['dependencies_audited'] = True
        refusals2, _, _ = G.allowlist_verdicts(c, allow, {b.name for b in B.BRANCHES})
        self.assertNotIn('REFUSE_UNRESOLVED_DEPENDENCY', refusals2)

    def test_an_omitted_member_duplicate_and_extra_key_refuse(self):
        job, result, rows_by_vid = synthetic_v3_battle(holder=True)
        missing_comp = _compare_v3(job, result, rows_by_vid, {'own_moves': stub_reader(omit='filler3'), 'wire': stub_reader()})
        self.assertGreater(missing_comp['counts']['missing'], 0)
        self.assertGreater(missing_comp['counts']['roster'], 0)

        dup_comp = _compare_v3(job, result, rows_by_vid, {'own_moves': stub_reader(duplicate=True), 'wire': stub_reader()})
        self.assertGreater(dup_comp['counts']['duplicate'], 0)
        self.assertGreater(dup_comp['counts']['roster'], 0)

        extra_comp = _compare_v3(job, result, rows_by_vid, {'own_moves': stub_reader(extra_move=True), 'wire': stub_reader()})
        self.assertGreater(extra_comp['counts']['extra'], 0)

    def test_a_raising_reader_refuses_as_a_reader_error_not_a_mechanics_refusal(self):
        def broken(lines, request, maximum_pp):
            raise TypeError("OwnMoveHistory.__init__() missing 1 required keyword-only argument: 'pressure_species'")
        job, result, rows_by_vid = synthetic_v3_battle(holder=True)
        comp = _compare_v3(job, result, rows_by_vid, {'own_moves': broken, 'wire': stub_reader()})
        self.assertGreater(comp['counts']['errors'], 0)
        self.assertEqual(comp['counts']['mismatches'], 0)
        self.assertEqual(comp['errors'][0]['type'], 'TypeError')
        self.assertIn('pressure_species', comp['errors'][0]['message'])

    def test_an_absent_reader_refuses(self):
        job, result, rows_by_vid = synthetic_v3_battle(holder=True)
        one = _compare_v3(job, result, rows_by_vid, {'own_moves': stub_reader()})
        self.assertGreater(one['counts']['missing'], 0)
        self.assertNotEqual(one['readers'], sorted(R.READERS))

        none = _compare_v3(job, result, rows_by_vid, {})
        self.assertEqual(none['readers'], [])
        self.assertEqual(none['counts']['missing'], none['counts']['expected'])

    def test_registered_impossibility_predicates(self):
        self.assertTrue(G.IMPOSSIBLE_PREDICATES['IMPOSSIBLE_RECOIL_UNDER_ROCK_HEAD']('INTERRUPT_RECOIL', [{'ability': 'rockhead'}], {}))
        self.assertFalse(G.IMPOSSIBLE_PREDICATES['IMPOSSIBLE_RECOIL_UNDER_ROCK_HEAD']('INTERRUPT_RECOIL', [{'ability': 'pressure'}], {}))

        prio_census = {'tokens': {'moves': {
            'extremespeed': {'signature': {'facts': {'priority': 1}}},
            'psychic': {'signature': {'facts': {'priority': 0}}},
        }}}
        self.assertTrue(G.IMPOSSIBLE_PREDICATES['IMPOSSIBLE_SAME_TURN_PRIORITY_MOVE'](
            'ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT', [], prio_census, (('OURS', 'r1', 'extremespeed'),)))
        self.assertFalse(G.IMPOSSIBLE_PREDICATES['IMPOSSIBLE_SAME_TURN_PRIORITY_MOVE'](
            'ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT', [], prio_census, (('OURS', 'r1', 'psychic'),)))

    def test_absence_closures_refuse_a_reachable_absent_branch_by_name(self):
        c = census(*ROWS)
        self.assertEqual(B.absence_findings(c), {})
        # a Curse carrier with Color Change could become a Ghost: CURSE_GHOST is no longer closed
        c2 = census(*ROWS, row('kecleon', 0, ('curse', 'bodyslam', 'rest', 'surf'), 'colorchange'))
        c2['tokens']['moves']['curse'] = {'rows': 1, 'name': 'Curse', 'signature': sig('curse')}
        self.assertIn('CURSE_GHOST', B.absence_findings(c2))
        # an OHKO move with Sturdy present
        c3 = census(*ROWS, row('donphan', 0, ('fissure', 'bodyslam', 'rest', 'surf'), 'sturdy'))
        c3['tokens']['moves']['fissure'] = {'rows': 1, 'name': 'Fissure', 'signature': sig('fissure')}
        c3['tokens']['abilities']['sturdy'] = {'rows': 1, 'signature': {'kind': 'ability', 'id': 'sturdy', 'sha256': 's', 'unresolved': [], 'dynamic_calls': 0}}
        self.assertTrue(B.required(B.BY_NAME['PAID_BUT_FAILED/STURDY'], c3))   # no longer absent: the branch is required
        self.assertFalse(B.required(B.BY_NAME['PAID_BUT_FAILED/STURDY'], census(*ROWS)))
        # Mimic generated
        c4 = census(*ROWS)
        c4['tokens']['moves']['mimic'] = {'rows': 2, 'name': 'Mimic', 'signature': sig('mimic')}
        self.assertIn('MIMIC_COPIED_SLOT', B.absence_findings(c4))

    def test_registered_absent_inventory_and_identity_must_match_exactly(self):
        c = census(*ROWS)
        c['identity'] = {'sha256': 'id-1'}
        c['inventory'] = {m: {'target': 'normal', 'flags': [], 'primary': {}, 'secondaries': []} for m in MOVES}
        good = {'census_identity_sha256': 'id-1', 'absent': B.absent_inventory(c)}
        refusals, _ = G.registration_check(c, good, B)
        self.assertEqual(refusals, [])
        self.assertIn('REFUSE_REGISTRATION_MISSING', G.registration_check(c, None, B)[0])
        self.assertIn('REFUSE_CENSUS_IDENTITY', G.registration_check(c, dict(good, census_identity_sha256='id-2'), B)[0])
        # a registered absent branch that the census now makes required refuses by its name
        c2 = census(*ROWS, row('donphan', 0, ('fissure', 'bodyslam', 'rest', 'surf'), 'sturdy'))
        c2['identity'] = {'sha256': 'id-1'}
        c2['inventory'] = dict(c['inventory'], fissure={'target': 'normal', 'flags': [], 'primary': {'ohko': True}, 'secondaries': []})
        c2['tokens']['moves']['fissure'] = {'rows': 1, 'name': 'Fissure', 'signature': sig('fissure')}
        c2['tokens']['abilities']['sturdy'] = {'rows': 1, 'signature': {'kind': 'ability', 'id': 'sturdy', 'sha256': 's', 'unresolved': [], 'dynamic_calls': 0}}
        refusals, _ = G.registration_check(c2, good, B)
        self.assertIn('REFUSE_ABSENT_BRANCH_REQUIRED_PAID_BUT_FAILED_STURDY', refusals)

    def test_a_blocked_secondary_is_not_a_paid_but_failed_route(self):
        c = census(row('slowbro', 0, ('surf', 'icebeam', 'rest', 'bodyslam'), 'owntempo'))
        c['tokens']['abilities']['owntempo']['rows'] = 1
        c['inventory'] = {m: {'target': 'normal', 'flags': [], 'primary': {}, 'secondaries': []} for m in MOVES}
        c['inventory']['surf']['secondaries'] = [{'chance': 10, 'volatileStatus': 'confusion'}]
        self.assertFalse(B.required(B.BY_NAME['PAID_BUT_FAILED/OWNTEMPO'], c))
        self.assertEqual(B.blocked_secondaries(c, B.BLOCKS['owntempo']), ['surf'])
        c['inventory']['surf']['primary'] = {'volatileStatus': 'confusion'}
        self.assertTrue(B.required(B.BY_NAME['PAID_BUT_FAILED/OWNTEMPO'], c))

    def test_partial_levitate_refuses_by_name_and_all_or_none_passes(self):
        partial = census(*ROWS, row('claydol', 0, ('surf', 'icebeam', 'rest', 'bodyslam'), 'levitate'),
                         row('claydol', 1, ('surf', 'icebeam', 'rest', 'tackle'), 'sturdy'))
        refusals, evidence = G.species_uniformity(partial)
        self.assertEqual(refusals, ['REFUSE_PARTIAL_LEVITATE'])
        self.assertEqual(evidence['partial_levitate'], {'claydol': {'levitate': 1, 'sturdy': 1}})
        whole = census(*ROWS, row('claydol', 0, ('surf', 'icebeam', 'rest', 'bodyslam'), 'levitate'),
                       row('claydol', 1, ('surf', 'icebeam', 'rest', 'tackle'), 'levitate'))
        self.assertEqual(G.species_uniformity(whole)[0], [])

    def test_source_baton_pass_reopens_by_name(self):
        c = census(*ROWS)
        self.assertNotIn('ATTRACT_SOURCE_BATON_PASS', B.absence_findings(c))
        self.assertIn('ATTRACT_SOURCE_BATON_PASS', B.absent_inventory(c))
        cc = census(*ROWS, row('clefable', 0, ('batonpass', 'bodyslam', 'rest', 'surf'), 'cutecharm'))
        self.assertIn('ATTRACT_SOURCE_BATON_PASS', B.absence_findings(cc))
        tr = census(*ROWS, row('porygon2', 0, ('batonpass', 'bodyslam', 'rest', 'surf'), 'trace'))
        self.assertIn('ATTRACT_SOURCE_BATON_PASS', B.absence_findings(tr))

    def test_variant_type_change_and_empty_ability_refuse(self):
        changed = census(*ROWS, row('castform', 0, ('surf', 'icebeam', 'rest', 'bodyslam'), 'forecast'))
        flying = dict(row('castform', 1, ('surf', 'icebeam', 'rest', 'tackle'), 'forecast'), types=['Flying'])
        changed['rows'].append(flying)
        self.assertIn('REFUSE_VARIANT_TYPE_CHANGE', G.species_uniformity(changed)[0])
        empty = census(*ROWS, row('ditto', 0, ('surf',), ''))
        self.assertIn('REFUSE_EMPTY_ABILITY_VARIANT', G.species_uniformity(empty)[0])

    def test_census_absence_is_reported_absent_in_v3_population(self):
        c = census(row('snorlax', 0, ('bodyslam', 'rest', 'surf', 'icebeam'), 'thickfat'))
        self.assertFalse(B.required(B.BY_NAME['PRESSURE_FOE_HOLDER'], c))
        self.assertTrue(B.required(B.BY_NAME['PRESSURE_FOE_NONHOLDER'], c))
        self.assertIn('PRESSURE_FOE_HOLDER', B.absent_inventory(c))
        self.assertNotIn('PRESSURE_FOE_NONHOLDER', B.absent_inventory(c))
        production, _ = R.production_population(c, B, G.IMPOSSIBLE_PREDICATES, ())
        self.assertNotIn('PRESSURE_FOE_HOLDER', production)
        self.assertIn('PRESSURE_FOE_NONHOLDER', production)

    def test_census_identity_binds_rows_and_signatures(self):
        c = census(*ROWS)
        base = C.census_identity('src-1', c['rows'], c['tokens'])
        same = C.census_identity('src-1', c['rows'], c['tokens'])
        self.assertEqual(base['sha256'], same['sha256'])

        changed_row = [dict(r) for r in c['rows']]
        changed_row[0]['level'] += 1
        self.assertNotEqual(base['sha256'], C.census_identity('src-1', changed_row, c['tokens'])['sha256'])

        changed_tokens = json.loads(json.dumps(c['tokens']))
        changed_tokens['moves']['surf']['signature']['sha256'] = 'sig-mutated'
        self.assertNotEqual(base['sha256'], C.census_identity('src-1', c['rows'], changed_tokens)['sha256'])

    def test_load_allowlist_and_impossible_validate_schema_and_predicates(self):
        loaded_allow = G.load_allowlist()
        self.assertTrue(loaded_allow['by_signature'])
        loaded_imp = G.load_impossible()
        self.assertTrue(set(loaded_imp['by_name']) <= set(G.IMPOSSIBLE_PREDICATES))

        with tempfile.TemporaryDirectory() as tmp:
            bad_schema = Path(tmp) / 'bad_allow.json'
            bad_schema.write_text(json.dumps({'schema': 'wrong', 'entries': []}), encoding='utf-8')
            with self.assertRaises(G.GuardInputError):
                G.load_allowlist(bad_schema)

            bad_imp = Path(tmp) / 'bad_imp.json'
            bad_imp.write_text(json.dumps({'entries': [{'name': 'NO_SUCH_PREDICATE'}]}), encoding='utf-8')
            with self.assertRaises(G.GuardInputError):
                G.load_impossible(bad_imp)

    def test_run_prerequisites_reports_missing_failed_and_passed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            missing = tmp_dir / 'absent.py'
            with mock.patch.object(G, 'PREREQUISITES', missing):
                self.assertEqual(G.run_prerequisites(None)['status'], 'missing')

            no_fn = tmp_dir / 'no_fn.py'
            no_fn.write_text('X = 1\n', encoding='utf-8')
            with mock.patch.object(G, 'PREREQUISITES', no_fn):
                self.assertEqual(G.run_prerequisites(None)['status'], 'missing')

            failing = tmp_dir / 'failing.py'
            failing.write_text('def run_prerequisites(h, source=None, mechanics_root=None):\n    return {"passed": False}\n', encoding='utf-8')
            with mock.patch.object(G, 'PREREQUISITES', failing):
                self.assertEqual(G.run_prerequisites(None)['status'], 'failed')

            passing = tmp_dir / 'passing.py'
            passing.write_text('def run_prerequisites(h, source=None, mechanics_root=None):\n    return {"passed": True}\n', encoding='utf-8')
            with mock.patch.object(G, 'PREREQUISITES', passing):
                self.assertEqual(G.run_prerequisites(None)['status'], 'passed')

    def test_main_delegates_to_v3_run_main(self):
        with mock.patch.object(R, 'main', return_value=0) as mocked:
            self.assertEqual(G.main(['--set-source', 'x']), 0)
            mocked.assert_called_once_with(['--set-source', 'x'])


if __name__ == '__main__':
    unittest.main()
