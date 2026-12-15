"""Nightly: synthetic schema-v2 trace tests and near-miss breaks for B1 branch predicates (families 1).

Every trace is built strictly to SOURCE-GUARD-L5-EVENT-SCHEMA-v2.md (monotone trace seq, turn, step, stable actor
{side, member, name}, explicit one-to-one surcharge links, action slot/pp_before, Transform moves_before, and full
boundaries with oracle truth) and runs directly through the production ``a2_source_guard_scripts.reach`` checker.
"""
import copy
import unittest

from gpu_engine import a2_source_guard_scripts as S
from gpu_engine import a2_source_guard_sim as SIM

B1_SCRIPTS = (
    'PRESSURE_FOE_HOLDER', 'PRESSURE_FOE_NONHOLDER',
    'MOVE_COST_TARGET_PRESSURE', 'MOVE_COST_TARGET_PLAIN',
    'MOVE_COST_SELF_PRESSURE', 'MOVE_COST_SELF_PLAIN',
    'MOVE_COST_ALLYTEAM_PRESSURE', 'MOVE_COST_ALLYTEAM_PLAIN',
    'MOVE_COST_MUSTPRESSURE_PRESSURE', 'MOVE_COST_MUSTPRESSURE_PLAIN',
    'MOVE_COST_HIDDENPOWER_PRESSURE', 'MOVE_COST_HIDDENPOWER_PLAIN',
    'MOVE_COST_RETURN_PRESSURE', 'MOVE_COST_RETURN_PLAIN',
    'CURSE_NONGHOST_PRESSURE', 'CURSE_NONGHOST_PLAIN',
    'ACQUIRED_PRESSURE_GAIN_TRANSFORM', 'ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT',
    'OWN_TRANSFORM_RECOPY', 'OWN_TRANSFORM_RECOPY_RESTORE',
    'TRACE_PRESSURE', 'ACQUISITION_RESET', 'PRESSURE_ACROSS_OWNER_SWAP',
    'SOLARBEAM_CHARGE_PRESSURE', 'SOLARBEAM_CHARGE_PLAIN',
    'SOLARBEAM_CHARGE_INTERRUPTED_PRESSURE', 'SOLARBEAM_CHARGE_INTERRUPTED_PLAIN',
    'SOLARBEAM_SUN_PLAIN', 'SOLARBEAM_SUN_PRESSURE',
    'HYPERBEAM_RECHARGE_PRESSURE', 'HYPERBEAM_RECHARGE_PLAIN',
    'SELF_EXIT_BATONPASS_PRESSURE', 'SELF_EXIT_BATONPASS_PLAIN',
    'DRAG_ORDINARY', 'REENTRY_PRESSURE', 'REENTRY_PLAIN', 'FORCE_SWITCH', 'WAIT',
    'STRUGGLE_PRESSURE', 'STRUGGLE_PLAIN', 'STRUGGLE_CHOICEBAND',
)


def _row(vid, display, ability, item, moves, level=80):
    return {'variant_id': vid, 'display': display, 'species': display.lower().replace(' ', ''), 'index': 0,
            'level': level, 'ability': ability, 'item': item, 'moves': list(moves)}


ROWS = {
    'venomoth': _row('venomoth', 'Venomoth', 'shielddust', 'leftovers',
                     ['hiddenpowerfire', 'psychic', 'signalbeam', 'sludgebomb']),
    'clefable': _row('clefable', 'Clefable', 'cutecharm', 'leftovers',
                     ['calmmind', 'icebeam', 'softboiled', 'thunderbolt']),
    'articuno': _row('articuno', 'Articuno', 'pressure', 'leftovers',
                     ['healbell', 'icebeam', 'rest', 'roar']),
    'cloyster': _row('cloyster', 'Cloyster', 'shellarmor', 'leftovers',
                     ['explosion', 'icebeam', 'rapidspin', 'spikes']),
    'venusaur': _row('venusaur', 'Venusaur', 'overgrow', 'leftovers',
                     ['earthquake', 'hiddenpowergrass', 'leechseed', 'sludgebomb']),
    'pidgeot': _row('pidgeot', 'Pidgeot', 'keeneye', 'leftovers',
                    ['hiddenpowerground', 'quickattack', 'return', 'wingattack']),
    'snorlax': _row('snorlax', 'Snorlax', 'immunity', 'leftovers',
                    ['bodyslam', 'curse', 'earthquake', 'rest']),
    'suicune': _row('suicune', 'Suicune', 'pressure', 'leftovers',
                    ['calmmind', 'icebeam', 'substitute', 'surf']),
    'blastoise': _row('blastoise', 'Blastoise', 'torrent', 'leftovers',
                      ['icebeam', 'rapidspin', 'rest', 'surf']),
    'ditto': _row('ditto', 'Ditto', 'limber', 'metalpowder', ['transform']),
    'gardevoir': _row('gardevoir', 'Gardevoir', 'trace', 'leftovers',
                      ['calmmind', 'firepunch', 'psychic', 'willowisp']),
    'victreebel': _row('victreebel', 'Victreebel', 'chlorophyll', 'leftovers',
                       ['hiddenpowerfire', 'sleeppowder', 'sludgebomb', 'solarbeam']),
    'groudon': _row('groudon', 'Groudon', 'drought', 'leftovers',
                    ['earthquake', 'fireblast', 'rockslide', 'swordsdance']),
    'slaking': _row('slaking', 'Slaking', 'truant', 'choiceband',
                    ['doubleedge', 'earthquake', 'hyperbeam', 'shadowball']),
    'jolteon': _row('jolteon', 'Jolteon', 'voltabsorb', 'leftovers',
                    ['batonpass', 'hiddenpowerice', 'substitute', 'thunderbolt']),
    'skarmory': _row('skarmory', 'Skarmory', 'keeneye', 'leftovers',
                     ['drillpeck', 'rest', 'spikes', 'whirlwind']),
    'lugia': _row('lugia', 'Lugia', 'pressure', 'leftovers',
                  ['aeroblast', 'calmmind', 'recover', 'whirlwind']),
    'charizard': _row('charizard', 'Charizard', 'blaze', 'choiceband',
                      ['earthquake', 'fireblast', 'hiddenpowerflying', 'rockslide']),
}


def _ident(row):
    return {'name': row['display'], 'species': row['display'], 'level': row['level'], 'ability': row['ability'],
            'item': row['item'], 'gender': 'N', 'moves': list(row['moves'])}


def _base_slots(row, pp_map=None, maxpp=16):
    pp_map = pp_map or {}
    out = []
    for m in row['moves']:
        cm = S._canon(m)
        mx = 16 if cm == 'transform' else maxpp
        pp = pp_map.get(m, pp_map.get(cm, mx))
        out.append([m, pp, mx])
    return out


class TraceBuilder:
    """Builds a schema-v2 compliant synthetic job + result for one battle."""

    def __init__(self, role_vids, move=None, move_holder='OURS'):
        self.role_vids = dict(role_vids)
        self.teams = {'p1': [], 'p2': []}
        self.roles = {}
        self.actors = {}
        for role in ('OURS', 'OURS2', 'FOE', 'FOE2'):
            if role not in role_vids:
                continue
            row = ROWS[role_vids[role]]
            side = 'p1' if role.startswith('OURS') else 'p2'
            idx = len(self.teams[side])
            self.roles[role] = {'side': side, 'index': idx, 'variant_id': row['variant_id']}
            self.actors[role] = {'side': side, 'member': idx, 'name': row['display']}
            self.teams[side].append(_ident(row))
        self.job = {'roles': self.roles, 'bench': [], 'move': move, 'call': None,
                    'move_holder': move_holder, 'setup': 0, 'attempt': 0}
        self.trace = []
        self.log = []
        self.events = []
        self.boundaries = []
        self.choices = []
        self.turn = 1
        self.step = 0
        self.next_aid = 0

    def _push(self, kind, **kw):
        entry = {'seq': len(self.trace), 'kind': kind, 'turn': self.turn, 'step': self.step}
        entry.update(kw)
        self.trace.append(entry)
        return entry['seq']

    def line(self, text):
        at = len(self.log)
        self.log.append(text)
        self._push('line', at=at)
        return at

    def event(self, k, **kw):
        seq = len(self.events)
        tseq = self._push('event', event=seq)
        ev = {'k': k, 'seq': seq, 'tseq': tseq, 'at': len(self.log), 'action': kw.pop('action', None)}
        ev.update(kw)
        self.events.append(ev)
        return ev

    def choice(self, side, choice_str, mon_role=None, slot=None, move=None, copied=False):
        ci = None
        if mon_role is not None and slot is not None and move is not None:
            ci = len(self.choices)
            self.choices.append({'step': self.step, 'side': side, 'mon': self.actors[mon_role]['name'],
                                 'token': f'use {move}', 'slot': slot, 'move': move, 'copied': copied})
        self._push('choice', side=side, choice=choice_str, choice_index=ci)

    def request(self, request=None, truth=None, wait=False):
        req = dict(request or {})
        if wait:
            req['wait'] = True
        b_idx = len(self.boundaries)
        tseq = self._push('request', side='p1', boundary=b_idx, wait=bool(req.get('wait')))
        self.boundaries.append({'at': len(self.log), 'line': len(self.log), 'raw_line': len(self.log),
                                'request': req, 'truth': truth if truth is not None else self.default_truth(), 'tseq': tseq})
        return b_idx

    def default_truth(self, p1_overrides=None, foe_role='FOE', foe_ability=None, foe_fainted=False):
        p1_overrides = p1_overrides or {}
        p1 = {}
        for role, spec in self.roles.items():
            if spec['side'] != 'p1':
                continue
            row = ROWS[self.role_vids[role]]
            ov = p1_overrides.get(role, {})
            base = ov.get('base', _base_slots(row, ov.get('pp')))
            cur = ov.get('current', [[s[0], s[1], s[2], False] for s in base])
            p1[row['display']] = {
                'fainted': ov.get('fainted', False),
                'active': ov.get('active', role == 'OURS'),
                'transformed': ov.get('transformed', False),
                'ability': ov.get('ability', row['ability']),
                'status': ov.get('status', ''),
                'hp': ov.get('hp', 0 if ov.get('fainted') else 100),
                'base': base,
                'current': cur,
            }
        p2a = None
        if foe_role is not None and foe_role in self.roles:
            frow = ROWS[self.role_vids[foe_role]]
            p2a = {'name': frow['display'], 'ability': foe_ability or frow['ability'],
                   'fainted': foe_fainted, 'transformed': False}
        return {'p1': p1, 'p2_active': p2a}

    def run_and_pay(self, role, move, *, foe_role='FOE', foe_ability=None, surcharge=0, copied=False,
                    slot=None, pp_before=16, base_before=16, paid=1, bounded_surcharge_paid=None,
                    root_move=None, add_choice=True, move_line=None):
        mon = self.actors[role]
        foe = self.actors[foe_role]
        frow = ROWS[self.role_vids[foe_role]]
        fab = frow['ability'] if foe_ability is None else foe_ability
        cm = S._canon(move)
        rm = S._canon(root_move or move)
        if slot is None:
            row_moves = [S._canon(m) for m in ROWS[self.role_vids[role]]['moves']]
            slot = row_moves.index(cm) if cm in row_moves else 0
        if add_choice:
            self.choice(mon['side'], f'move {slot + 1}', mon_role=role, slot=slot, move=move, copied=copied)
        aid = self.next_aid
        self.next_aid += 1
        self.event('action', aid=aid, kind='run', parent=None, root=aid, mon=mon, move=rm,
                   source=None, slot=slot, pp_before=pp_before, step=self.step, turn=self.turn)
        self.event('run', action=aid, mon=mon, move=cm)
        pp_after = pp_before - paid
        base_slot = -1 if copied else slot
        base_after = base_before if copied else (base_before - paid)
        base_pay = self.event('pay', action=aid, mon=mon, move=cm, amount=1, paid=paid,
                              slot=slot, base_slot=base_slot, pp_before=pp_before, pp_after=pp_after,
                              base_before=base_before, base_after=base_after, copied=copied,
                              foe=foe, foe_ability=fab, surcharge_of=[], nominal_extra=0)
        if move_line:
            self.line(move_line)
        surcharge_ev = None
        pressure_ev = None
        if surcharge:
            spaid = (0 if pp_after == 0 else surcharge) if bounded_surcharge_paid is None else bounded_surcharge_paid
            p_seq = len(self.events)
            s_seq = p_seq + 1
            pressure_ev = self.event('pressure', action=aid, holder=foe, holder_ability=fab, user=mon, move=cm,
                                     extra=surcharge, surcharge_seq=s_seq, charged_move=cm, charged_slot=slot)
            s_pp_after = pp_after - spaid
            s_base_after = base_after if copied else (base_after - spaid)
            surcharge_ev = self.event('pay', action=aid, mon=mon, move=cm, amount=surcharge, paid=spaid,
                                      slot=slot, base_slot=base_slot, pp_before=pp_after, pp_after=s_pp_after,
                                      base_before=base_after, base_after=s_base_after, copied=copied,
                                      foe=foe, foe_ability=fab, surcharge_of=[p_seq], nominal_extra=surcharge)
        self.event('action_end', aid=aid)
        return aid, base_pay, pressure_ev, surcharge_ev

    def build(self):
        return {
            'sets': {'p1': copy.deepcopy(self.teams['p1']), 'p2': copy.deepcopy(self.teams['p2'])},
            'trace': copy.deepcopy(self.trace),
            'log': list(self.log),
            'events': copy.deepcopy(self.events),
            'boundaries': copy.deepcopy(self.boundaries),
            'choices': copy.deepcopy(self.choices),
            'errors': [], 'lines': [], 'raw_lines': [], 'seed': [1, 2, 3, 4], 'tweaks': [],
        }


def _reach(script_name, tb):
    return S.reach(S.SCRIPTS[script_name], tb.job, tb.build(), ROWS)


def _simple_paid_faint(script_name, ours_vid, foe_vid, move, *, surcharge=0, foe_ability=None, paid=1):
    tb = TraceBuilder({'OURS': ours_vid, 'FOE': foe_vid}, move=move)
    tb.request()
    tb.run_and_pay('OURS', move, foe_ability=foe_ability, surcharge=surcharge, paid=paid)
    tb.line(f'|faint|p1a: {ROWS[ours_vid]["display"]}')
    used = paid + surcharge
    pp_after = 16 - used
    tb.request({'forceSwitch': [True]}, tb.default_truth({'OURS': {'fainted': True, 'active': False, 'pp': {move: pp_after}}}))
    return tb


class CoverageInventoryTests(unittest.TestCase):
    def test_all_b1_scripts_declare_predicate_coverage_and_reconstruction_boundary(self):
        self.assertEqual(len(B1_SCRIPTS), 41)
        for name in B1_SCRIPTS:
            script = S.SCRIPTS[name]
            self.assertTrue(script.covers, f'{name} missing covers declaration')
            self.assertIn('reconstruction', script.covers, f'{name} missing reconstruction class')
            self.assertTrue(all(isinstance(c, str) and c == c.lower() for c in script.covers), name)
            dummy_rows = {role: _row(vid, role, 'torrent', 'leftovers',
                                     list(dict.fromkeys([m for m in (script.move, script.call, 'surf', 'psychic') if m])))
                          for role, vid in script.roles.items()}
            steps = script.reach(S.R(dummy_rows, script.move, script.call, 0, {}, script))
            real = [s for s in steps if s != S.NOREQ and s[0] not in ('nopay', 'check')]
            self.assertEqual(real[-1][0], 'request', f'{name} must end with a reconstruction request')
            self.assertEqual(steps[-1][0], 'check', f'{name} must end with a reconstruction check')
            self.assertEqual(steps[-1][1], 'b1_recon', f'{name} must end with b1_recon')
            for s in steps:
                if s[0] == 'check':
                    self.assertIn(s[1], S.CHECKS, f'{name} references unregistered check {s[1]!r}')

    def test_every_script_in_registry_declares_nonempty_covers(self):
        for name, script in S.SCRIPTS.items():
            self.assertTrue(script.covers, f'{name} has empty covers')


class DirectChargeAndSurchargeTests(unittest.TestCase):
    def test_direct_pressure_and_plain_scripts_reach(self):
        cases = (
            ('PRESSURE_FOE_HOLDER', 'venomoth', 'suicune', 'hiddenpowerfire', 1),
            ('PRESSURE_FOE_NONHOLDER', 'venomoth', 'blastoise', 'hiddenpowerfire', 0),
            ('MOVE_COST_TARGET_PRESSURE', 'venomoth', 'suicune', 'psychic', 1),
            ('MOVE_COST_TARGET_PLAIN', 'venomoth', 'blastoise', 'psychic', 0),
            ('MOVE_COST_SELF_PRESSURE', 'clefable', 'suicune', 'calmmind', 0),
            ('MOVE_COST_SELF_PLAIN', 'clefable', 'blastoise', 'calmmind', 0),
            ('MOVE_COST_ALLYTEAM_PRESSURE', 'articuno', 'suicune', 'healbell', 0),
            ('MOVE_COST_ALLYTEAM_PLAIN', 'articuno', 'blastoise', 'healbell', 0),
            ('MOVE_COST_MUSTPRESSURE_PRESSURE', 'cloyster', 'suicune', 'spikes', 1),
            ('MOVE_COST_MUSTPRESSURE_PLAIN', 'cloyster', 'blastoise', 'spikes', 0),
            ('MOVE_COST_HIDDENPOWER_PRESSURE', 'venusaur', 'suicune', 'hiddenpowergrass', 1),
            ('MOVE_COST_HIDDENPOWER_PLAIN', 'venusaur', 'blastoise', 'hiddenpowergrass', 0),
            ('MOVE_COST_RETURN_PRESSURE', 'pidgeot', 'suicune', 'return', 1),
            ('MOVE_COST_RETURN_PLAIN', 'pidgeot', 'blastoise', 'return', 0),
            ('CURSE_NONGHOST_PRESSURE', 'snorlax', 'suicune', 'curse', 0),
            ('CURSE_NONGHOST_PLAIN', 'snorlax', 'blastoise', 'curse', 0),
        )
        for name, ours, foe, mv, sur in cases:
            with self.subTest(script=name):
                res = _reach(name, _simple_paid_faint(name, ours, foe, mv, surcharge=sur))
                self.assertTrue(res['reached'], f'{name}: {res}')

    def test_near_miss_zero_paid(self):
        tb = _simple_paid_faint('PRESSURE_FOE_HOLDER', 'venomoth', 'suicune', 'psychic', surcharge=1, paid=0)
        self.assertFalse(_reach('PRESSURE_FOE_HOLDER', tb)['reached'])

    def test_near_miss_missing_extra(self):
        tb = _simple_paid_faint('PRESSURE_FOE_HOLDER', 'venomoth', 'suicune', 'psychic', surcharge=0)
        self.assertFalse(_reach('PRESSURE_FOE_HOLDER', tb)['reached'])

    def test_near_miss_unlinked_extra(self):
        tb = _simple_paid_faint('PRESSURE_FOE_HOLDER', 'venomoth', 'suicune', 'psychic', surcharge=1)
        for e in tb.events:
            if e['k'] == 'pressure':
                e['surcharge_seq'] = None
        self.assertFalse(_reach('PRESSURE_FOE_HOLDER', tb)['reached'])

    def test_near_miss_duplicated_extra_linked_and_unlinked(self):
        # Duplicated linked surcharge (total surcharge 2)
        tb = _simple_paid_faint('PRESSURE_FOE_HOLDER', 'venomoth', 'suicune', 'psychic', surcharge=2)
        self.assertFalse(_reach('PRESSURE_FOE_HOLDER', tb)['reached'])
        # Unlinked second extra pay under the same root action
        tb2 = TraceBuilder({'OURS': 'venomoth', 'FOE': 'suicune'}, move='psychic')
        tb2.request()
        aid, _, _, _ = tb2.run_and_pay('OURS', 'psychic', surcharge=1)
        tb2.event('pay', action=aid, mon=tb2.actors['OURS'], move='psychic', amount=1, paid=1,
                  slot=1, base_slot=1, pp_before=14, pp_after=13, base_before=14, base_after=13,
                  copied=False, foe=tb2.actors['FOE'], foe_ability='pressure', surcharge_of=[], nominal_extra=0)
        tb2.line('|faint|p1a: Venomoth')
        tb2.request({'forceSwitch': [True]}, tb2.default_truth({'OURS': {'fainted': True, 'active': False}}))
        self.assertFalse(_reach('PRESSURE_FOE_HOLDER', tb2)['reached'])

    def test_near_miss_self_move_with_unexpected_surcharge_or_wrong_foe_context(self):
        tb_extra = _simple_paid_faint('MOVE_COST_SELF_PRESSURE', 'clefable', 'suicune', 'calmmind', surcharge=1)
        self.assertFalse(_reach('MOVE_COST_SELF_PRESSURE', tb_extra)['reached'])
        tb_plain_foe = _simple_paid_faint('MOVE_COST_SELF_PRESSURE', 'clefable', 'suicune', 'calmmind',
                                          surcharge=0, foe_ability='torrent')
        self.assertFalse(_reach('MOVE_COST_SELF_PRESSURE', tb_plain_foe)['reached'])

    def test_near_miss_wrong_charged_slot_base_and_surcharge(self):
        # Wrong slot on base pay (psychic is slot 1, claim slot 2)
        tb = TraceBuilder({'OURS': 'venomoth', 'FOE': 'suicune'}, move='psychic')
        tb.request()
        tb.run_and_pay('OURS', 'psychic', surcharge=1, slot=2)
        tb.line('|faint|p1a: Venomoth')
        tb.request({'forceSwitch': [True]}, tb.default_truth({'OURS': {'fainted': True, 'active': False}}))
        self.assertFalse(_reach('PRESSURE_FOE_HOLDER', tb)['reached'])
        # Correct holder & base slot, wrong charged slot on surcharge
        tb2 = _simple_paid_faint('PRESSURE_FOE_HOLDER', 'venomoth', 'suicune', 'psychic', surcharge=1)
        for e in tb2.events:
            if e['k'] == 'pay' and e['surcharge_of']:
                e['slot'] = 2
                e['base_slot'] = 2
            if e['k'] == 'pressure':
                e['charged_slot'] = 2
        self.assertFalse(_reach('PRESSURE_FOE_HOLDER', tb2)['reached'])

    def test_near_miss_correct_actor_on_wrong_action(self):
        tb = TraceBuilder({'OURS': 'venomoth', 'FOE': 'suicune'}, move='psychic')
        tb.request()
        tb.run_and_pay('OURS', 'psychic', surcharge=1, root_move='sludgebomb')
        tb.line('|faint|p1a: Venomoth')
        tb.request({'forceSwitch': [True]}, tb.default_truth({'OURS': {'fainted': True, 'active': False}}))
        self.assertFalse(_reach('PRESSURE_FOE_HOLDER', tb)['reached'])

    def test_near_miss_wait_as_reconstruction_boundary_and_request_in_window(self):
        # Final boundary is WAIT -> rejected
        tb = TraceBuilder({'OURS': 'venomoth', 'FOE': 'suicune'}, move='psychic')
        tb.request()
        tb.run_and_pay('OURS', 'psychic', surcharge=1)
        tb.line('|faint|p1a: Venomoth')
        tb.request(wait=True, truth=tb.default_truth({'OURS': {'fainted': True, 'active': False}}))
        self.assertFalse(_reach('PRESSURE_FOE_HOLDER', tb)['reached'])
        # Request inside the NOREQ window between pay and faint -> rejected
        tb2 = TraceBuilder({'OURS': 'venomoth', 'FOE': 'suicune'}, move='psychic')
        tb2.request()
        tb2.run_and_pay('OURS', 'psychic', surcharge=1)
        tb2.request(wait=True)
        tb2.line('|faint|p1a: Venomoth')
        tb2.request({'forceSwitch': [True]}, tb2.default_truth({'OURS': {'fainted': True, 'active': False}}))
        self.assertFalse(_reach('PRESSURE_FOE_HOLDER', tb2)['reached'])


class AcquisitionAndCopiedSlotTests(unittest.TestCase):
    def _build_same_turn(self, *, same_turn=True, req_in_window=False):
        tb = TraceBuilder({'OURS': 'suicune', 'FOE': 'ditto'}, move='surf')
        tb.request()
        tb.turn = 1
        tb.event('transform', mon=tb.actors['FOE'], donor=tb.actors['OURS'], ok=True,
                 ability='pressure', moves=[['surf', 5, 5]], moves_before=[['transform', 16, 16]])
        if req_in_window:
            tb.request(wait=True)
        if not same_turn:
            tb.turn = 2
        tb.run_and_pay('OURS', 'surf', foe_role='FOE', foe_ability='pressure', surcharge=1)
        tb.line('|faint|p1a: Suicune')
        tb.request({'forceSwitch': [True]}, tb.default_truth({'OURS': {'fainted': True, 'active': False}}))
        return tb

    def test_same_turn_acquisition_positive_and_near_misses(self):
        self.assertTrue(_reach('ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT', self._build_same_turn())['reached'])
        self.assertFalse(_reach('ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT', self._build_same_turn(same_turn=False))['reached'])
        self.assertFalse(_reach('ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT', self._build_same_turn(req_in_window=True))['reached'])

    def test_gain_transform_multi_turn(self):
        tb = TraceBuilder({'OURS': 'suicune', 'FOE': 'ditto'}, move='surf')
        tb.request()
        tb.event('transform', mon=tb.actors['FOE'], donor=tb.actors['OURS'], ok=True,
                 ability='pressure', moves=[['surf', 5, 5]], moves_before=[['transform', 16, 16]])
        tb.request({}, tb.default_truth(foe_role='FOE', foe_ability='pressure'))
        tb.turn, tb.step = 2, 1
        tb.run_and_pay('OURS', 'surf', foe_role='FOE', foe_ability='pressure', surcharge=1)
        tb.line('|faint|p1a: Suicune')
        tb.request({'forceSwitch': [True]}, tb.default_truth({'OURS': {'fainted': True, 'active': False}}, foe_ability='pressure'))
        self.assertTrue(_reach('ACQUIRED_PRESSURE_GAIN_TRANSFORM', tb)['reached'])

    def _build_recopy(self, *, restore=False, second_ok=True, copied_hits_real=False, unrestored=False, bad_moves_before=False):
        roles = {'OURS': 'ditto', 'FOE': 'ditto', 'FOE2': 'blastoise' if restore else 'suicune'}
        if restore:
            roles['OURS2'] = 'venusaur'
        tb = TraceBuilder(roles, move='transform')
        tb.request()
        # Turn 1: real Transform 16 -> 15 against plain Ditto
        tb.run_and_pay('OURS', 'transform', foe_role='FOE', foe_ability='limber', surcharge=0, pp_before=16, base_before=16)
        tb.event('transform', mon=tb.actors['OURS'], donor=tb.actors['FOE'], ok=True,
                 ability='limber', moves=[['transform', 5, 5]], moves_before=[['transform', 15, 16]])
        tb.request({}, tb.default_truth({'OURS': {'active': True, 'transformed': True, 'pp': {'transform': 15},
                                                  'current': [['transform', 5, 5, False]]}}))
        # Turn 2: FOE switches to FOE2, OURS uses copied Transform (5->3 vs Pressure, 5->4 vs plain)
        tb.turn, tb.step = 2, 1
        tb.line(f'|switch|p2a: {ROWS[roles["FOE2"]]["display"]}|')
        sur = 0 if restore else 1
        fab = 'torrent' if restore else 'pressure'
        aid, bp, _, sp = tb.run_and_pay('OURS', 'transform', foe_role='FOE2', foe_ability=fab, surcharge=sur,
                                        copied=True, slot=0, pp_before=5, base_before=15)
        if copied_hits_real:
            bp['base_slot'] = 0
            bp['base_after'] = 14
        copied_after = 4 if restore else 3
        mb_pp = 5 if bad_moves_before else copied_after
        tb.event('transform', mon=tb.actors['OURS'], donor=tb.actors['FOE2'], ok=second_ok,
                 ability=fab, moves=[['surf', 5, 5]], moves_before=[['transform', mb_pp, 5]])
        tb.request({}, tb.default_truth({'OURS': {'active': True, 'transformed': True, 'pp': {'transform': 15},
                                                  'current': [['surf', 5, 5, False]]}}))
        tb.turn, tb.step = 3, 2
        if restore:
            tb.choice('p1', 'switch 2')
            tb.line('|switch|p1a: Venusaur|')
            cur_after = [['surf', 5, 5, False]] if unrestored else [['transform', 15, 16, False]]
            tb.request({}, tb.default_truth({'OURS': {'active': False, 'fainted': False, 'transformed': False,
                                                      'pp': {'transform': 15}, 'current': cur_after},
                                             'OURS2': {'active': True}}))
        else:
            tb.event('run', mon=tb.actors['OURS'], move='surf')
            tb.line('|faint|p1a: Ditto')
            tb.request({'forceSwitch': [True]}, tb.default_truth({'OURS': {'active': False, 'fainted': True,
                                                                         'pp': {'transform': 15}}}))
        return tb

    def test_copied_slot_lifetime_positive_and_near_misses(self):
        self.assertTrue(_reach('OWN_TRANSFORM_RECOPY', self._build_recopy(restore=False))['reached'])
        self.assertTrue(_reach('OWN_TRANSFORM_RECOPY_RESTORE', self._build_recopy(restore=True))['reached'])
        # Near-miss: successful first copy with failed second copy
        self.assertFalse(_reach('OWN_TRANSFORM_RECOPY', self._build_recopy(restore=False, second_ok=False))['reached'])
        # Near-miss: copied payment applied to the real slot
        self.assertFalse(_reach('OWN_TRANSFORM_RECOPY', self._build_recopy(restore=False, copied_hits_real=True))['reached'])
        # Near-miss: moves_before fails to corroborate final copied balance
        self.assertFalse(_reach('OWN_TRANSFORM_RECOPY', self._build_recopy(restore=False, bad_moves_before=True))['reached'])
        # Near-miss: departure with an unrestored ledger (inactive & not transformed, but current != base)
        self.assertFalse(_reach('OWN_TRANSFORM_RECOPY_RESTORE', self._build_recopy(restore=True, unrestored=True))['reached'])

    def test_trace_pressure_positive_and_near_miss(self):
        tb = TraceBuilder({'OURS': 'suicune', 'FOE': 'gardevoir'}, move='surf')
        tb.line('|-ability|p2a: Gardevoir|Pressure|Trace|[from] ability: Trace|[of] p1a: Suicune')
        tb.event('ability', mon=tb.actors['FOE'], from_='trace', to='pressure', ok=True)
        tb.events[-1]['from'] = tb.events[-1].pop('from_')
        tb.request()
        tb.run_and_pay('OURS', 'surf', foe_role='FOE', foe_ability='pressure', surcharge=1)
        tb.line('|faint|p1a: Suicune')
        tb.request({'forceSwitch': [True]}, tb.default_truth({'OURS': {'fainted': True, 'active': False}}, foe_ability='pressure'))
        self.assertTrue(_reach('TRACE_PRESSURE', tb)['reached'])
        # Near-miss: ability change not from Trace
        tb.events[0]['from'] = 'roleplay'
        self.assertFalse(_reach('TRACE_PRESSURE', tb)['reached'])

    def test_acquisition_reset_and_owner_swap(self):
        # ACQUISITION_RESET
        tb = TraceBuilder({'OURS': 'suicune', 'FOE': 'ditto', 'FOE2': 'blastoise'}, move='surf')
        tb.request()
        tb.event('transform', mon=tb.actors['FOE'], donor=tb.actors['OURS'], ok=True,
                 ability='pressure', moves=[['surf', 5, 5]], moves_before=[['transform', 16, 16]])
        tb.request({}, tb.default_truth(foe_role='FOE', foe_ability='pressure'))
        tb.turn, tb.step = 2, 1
        tb.line('|switch|p2a: Blastoise|')
        tb.run_and_pay('OURS', 'surf', foe_role='FOE2', foe_ability='torrent', surcharge=0)
        tb.request({}, tb.default_truth(foe_role='FOE2', foe_ability='torrent'))
        tb.turn, tb.step = 3, 2
        tb.line('|switch|p2a: Ditto|')
        tb.run_and_pay('OURS', 'surf', foe_role='FOE', foe_ability='limber', surcharge=0)
        tb.line('|faint|p1a: Suicune')
        tb.request({'forceSwitch': [True]}, tb.default_truth({'OURS': {'fainted': True, 'active': False}}))
        self.assertTrue(_reach('ACQUISITION_RESET', tb)['reached'])

        # PRESSURE_ACROSS_OWNER_SWAP
        tb2 = TraceBuilder({'OURS': 'suicune', 'OURS2': 'venusaur', 'FOE': 'ditto'}, move='earthquake', move_holder='OURS2')
        tb2.request()
        tb2.event('transform', mon=tb2.actors['FOE'], donor=tb2.actors['OURS'], ok=True,
                  ability='pressure', moves=[['surf', 5, 5]], moves_before=[['transform', 16, 16]])
        tb2.request({}, tb2.default_truth(foe_role='FOE', foe_ability='pressure'))
        tb2.turn, tb2.step = 2, 1
        tb2.choice('p1', 'switch 2')
        tb2.line('|switch|p1a: Venusaur|')
        tb2.request({}, tb2.default_truth({'OURS': {'active': False}, 'OURS2': {'active': True}}, foe_role='FOE', foe_ability='pressure'))
        tb2.turn, tb2.step = 3, 2
        tb2.run_and_pay('OURS2', 'earthquake', foe_role='FOE', foe_ability='pressure', surcharge=1)
        tb2.line('|faint|p1a: Venusaur')
        tb2.request({'forceSwitch': [True]}, tb2.default_truth({'OURS': {'active': False}, 'OURS2': {'active': False, 'fainted': True}}, foe_ability='pressure'))
        self.assertTrue(_reach('PRESSURE_ACROSS_OWNER_SWAP', tb2)['reached'])


class SolarAndHyperBeamTests(unittest.TestCase):
    def test_solarbeam_charge_locked_request_and_near_misses(self):
        def make(*, include_pp=False, extra_move=False, pay_turn2=False):
            tb = TraceBuilder({'OURS': 'victreebel', 'FOE': 'suicune'}, move='solarbeam')
            tb.request()
            tb.run_and_pay('OURS', 'solarbeam', foe_role='FOE', foe_ability='pressure', surcharge=1)
            tb.line('|-prepare|p1a: Victreebel|Solar Beam|p2a: Suicune')
            m0 = {'id': 'solarbeam', 'move': 'Solar Beam'}
            if include_pp:
                m0['pp'] = 14
            moves = [m0, {'id': 'sludgebomb', 'move': 'Sludge Bomb'}] if extra_move else [m0]
            tb.request({'active': [{'moves': moves}]}, tb.default_truth({'OURS': {'pp': {'solarbeam': 14}}}))
            tb.turn, tb.step = 2, 1
            if pay_turn2:
                tb.run_and_pay('OURS', 'solarbeam', foe_role='FOE', foe_ability='pressure', surcharge=0, add_choice=False)
            else:
                tb.event('run', mon=tb.actors['OURS'], move='solarbeam')
            tb.line('|faint|p1a: Victreebel')
            tb.request({'forceSwitch': [True]}, tb.default_truth({'OURS': {'fainted': True, 'active': False, 'pp': {'solarbeam': 14}}}))
            return tb

        self.assertTrue(_reach('SOLARBEAM_CHARGE_PRESSURE', make())['reached'])
        self.assertFalse(_reach('SOLARBEAM_CHARGE_PRESSURE', make(include_pp=True))['reached'])
        self.assertFalse(_reach('SOLARBEAM_CHARGE_PRESSURE', make(extra_move=True))['reached'])
        self.assertFalse(_reach('SOLARBEAM_CHARGE_PRESSURE', make(pay_turn2=True))['reached'])

    def test_solarbeam_sun_excludes_charge_turn(self):
        def make(*, charge_only=False, req_before_fire=False):
            tb = TraceBuilder({'OURS': 'victreebel', 'FOE': 'groudon'}, move='solarbeam')
            tb.line('|-weather|SunnyDay|[from] ability: Drought|[of] p2a: Groudon')
            tb.request()
            tb.run_and_pay('OURS', 'solarbeam', foe_role='FOE', foe_ability='drought', surcharge=0)
            tb.line('|-prepare|p1a: Victreebel|Solar Beam')
            if req_before_fire:
                tb.request({'active': [{'moves': [{'id': 'solarbeam', 'move': 'Solar Beam'}]}]})
                tb.turn = 2
            if not charge_only:
                tb.line('|-anim|p1a: Victreebel|Solar Beam|p2a: Groudon')
            tb.line('|faint|p1a: Victreebel')
            tb.request({'forceSwitch': [True]}, tb.default_truth({'OURS': {'fainted': True, 'active': False}}))
            return tb

        self.assertTrue(_reach('SOLARBEAM_SUN_PLAIN', make())['reached'])
        self.assertFalse(_reach('SOLARBEAM_SUN_PLAIN', make(charge_only=True))['reached'])
        self.assertFalse(_reach('SOLARBEAM_SUN_PLAIN', make(req_before_fire=True))['reached'])

    def test_hyperbeam_recharge_request_and_near_misses(self):
        def make(*, recharge_id='recharge', include_pp=False, pay_turn2=False):
            tb = TraceBuilder({'OURS': 'slaking', 'FOE': 'suicune'}, move='hyperbeam')
            tb.request()
            tb.run_and_pay('OURS', 'hyperbeam', foe_role='FOE', foe_ability='pressure', surcharge=1)
            tb.line('|-mustrecharge|p1a: Slaking')
            m0 = {'id': recharge_id, 'move': 'Recharge'}
            if include_pp:
                m0['pp'] = 0
            tb.request({'active': [{'moves': [m0]}]}, tb.default_truth({'OURS': {'pp': {'hyperbeam': 14}}}))
            tb.turn, tb.step = 2, 1
            if pay_turn2:
                tb.run_and_pay('OURS', 'hyperbeam', foe_role='FOE', foe_ability='pressure', surcharge=0, add_choice=False)
            tb.line('|cant|p1a: Slaking|recharge')
            tb.line('|faint|p1a: Slaking')
            tb.request({'forceSwitch': [True]}, tb.default_truth({'OURS': {'fainted': True, 'active': False}}))
            return tb

        self.assertTrue(_reach('HYPERBEAM_RECHARGE_PRESSURE', make())['reached'])
        self.assertFalse(_reach('HYPERBEAM_RECHARGE_PRESSURE', make(recharge_id='hyperbeam'))['reached'])
        self.assertFalse(_reach('HYPERBEAM_RECHARGE_PRESSURE', make(include_pp=True))['reached'])
        self.assertFalse(_reach('HYPERBEAM_RECHARGE_PRESSURE', make(pay_turn2=True))['reached'])


class DepartureAndTransitionTests(unittest.TestCase):
    def test_baton_pass_positive_and_near_misses(self):
        def make(*, with_faint=False, use_drag=False):
            tb = TraceBuilder({'OURS': 'jolteon', 'OURS2': 'venusaur', 'FOE': 'suicune'}, move='batonpass')
            tb.request()
            tb.run_and_pay('OURS', 'batonpass', foe_role='FOE', foe_ability='pressure', surcharge=0,
                           move_line='|move|p1a: Jolteon|Baton Pass|p1a: Jolteon')
            if with_faint:
                tb.line('|faint|p1a: Jolteon')
            tb.request({'forceSwitch': [True]}, tb.default_truth({'OURS': {'fainted': with_faint, 'pp': {'batonpass': 15}}}))
            tb.step = 1
            tb.choice('p1', 'switch 2')
            tb.line('|drag|p1a: Venusaur|' if use_drag else '|switch|p1a: Venusaur|')
            tb.request({}, tb.default_truth({'OURS': {'active': False, 'fainted': with_faint, 'pp': {'batonpass': 15}},
                                             'OURS2': {'active': True}}))
            return tb

        self.assertTrue(_reach('SELF_EXIT_BATONPASS_PRESSURE', make())['reached'])
        self.assertFalse(_reach('SELF_EXIT_BATONPASS_PRESSURE', make(with_faint=True))['reached'])
        self.assertFalse(_reach('SELF_EXIT_BATONPASS_PRESSURE', make(use_drag=True))['reached'])

    def test_drag_ordinary_positive_and_near_misses(self):
        def make(foe_vid='skarmory', *, surcharge=0, with_phaze=True, use_switch=False):
            tb = TraceBuilder({'OURS': 'venomoth', 'OURS2': 'venusaur', 'FOE': foe_vid}, move='hiddenpowerfire')
            tb.request()
            tb.run_and_pay('OURS', 'hiddenpowerfire', foe_role='FOE', surcharge=surcharge)
            if with_phaze:
                tb.event('run', mon=tb.actors['FOE'], move='whirlwind')
                tb.line(f'|move|p2a: {ROWS[foe_vid]["display"]}|Whirlwind|p1a: Venomoth')
            tb.line('|switch|p1a: Venusaur|' if use_switch else '|drag|p1a: Venusaur|')
            tb.request({}, tb.default_truth({'OURS': {'active': False, 'fainted': False, 'pp': {'hiddenpowerfire': 15 - surcharge}},
                                             'OURS2': {'active': True}}))
            return tb

        self.assertTrue(_reach('DRAG_ORDINARY', make('skarmory', surcharge=0))['reached'])
        self.assertTrue(_reach('DRAG_ORDINARY', make('lugia', surcharge=1))['reached'])
        self.assertFalse(_reach('DRAG_ORDINARY', make('skarmory', with_phaze=False))['reached'])
        self.assertFalse(_reach('DRAG_ORDINARY', make('skarmory', use_switch=True))['reached'])

    def test_force_switch_and_wait_transitions(self):
        # FORCE_SWITCH
        tb = TraceBuilder({'OURS': 'venomoth', 'OURS2': 'venusaur', 'FOE': 'blastoise'}, move='hiddenpowerfire')
        tb.request()
        tb.run_and_pay('OURS', 'hiddenpowerfire', foe_role='FOE', surcharge=0)
        tb.line('|faint|p1a: Venomoth')
        tb.request({'forceSwitch': [True]}, tb.default_truth({'OURS': {'fainted': True, 'active': False, 'pp': {'hiddenpowerfire': 15}}}))
        tb.step = 1
        tb.choice('p1', 'switch 2')
        tb.line('|switch|p1a: Venusaur|')
        tb.request({}, tb.default_truth({'OURS': {'fainted': True, 'active': False, 'pp': {'hiddenpowerfire': 15}},
                                         'OURS2': {'active': True}}))
        self.assertTrue(_reach('FORCE_SWITCH', tb)['reached'])

        # WAIT
        tbw = TraceBuilder({'OURS': 'venomoth', 'FOE': 'blastoise', 'FOE2': 'suicune'}, move='hiddenpowerfire')
        tbw.request()
        tbw.run_and_pay('OURS', 'hiddenpowerfire', foe_role='FOE', surcharge=0)
        tbw.line('|faint|p2a: Blastoise')
        tbw.request(wait=True, truth=tbw.default_truth({'OURS': {'pp': {'hiddenpowerfire': 15}}}, foe_role='FOE', foe_fainted=True))
        tbw.step = 1
        tbw.line('|switch|p2a: Suicune|')
        tbw.request({}, tbw.default_truth({'OURS': {'pp': {'hiddenpowerfire': 15}}}, foe_role='FOE2'))
        tbw.turn, tbw.step = 2, 2
        tbw.run_and_pay('OURS', 'hiddenpowerfire', foe_role='FOE2', surcharge=1, pp_before=15, base_before=15)
        tbw.line('|faint|p1a: Venomoth')
        tbw.request({'forceSwitch': [True]}, tbw.default_truth({'OURS': {'fainted': True, 'active': False, 'pp': {'hiddenpowerfire': 13}}}, foe_role='FOE2'))
        self.assertTrue(_reach('WAIT', tbw)['reached'])
        # Near-miss: remove the decision request after WAIT (leaving only WAIT)
        tbw_bad = copy.deepcopy(tbw)
        tbw_bad.boundaries[1]['request']['wait'] = False
        self.assertFalse(_reach('WAIT', tbw_bad)['reached'])


class StruggleTests(unittest.TestCase):
    def test_struggle_pressure_bounded_and_near_misses(self):
        def make(*, non_zero_slot=False, real_pay_in_struggle=False):
            tb = TraceBuilder({'OURS': 'venomoth', 'FOE': 'suicune'}, move=None)
            tb.request()
            for idx, mv in enumerate(ROWS['venomoth']['moves']):
                tb.turn, tb.step = idx + 1, idx
                tb.choice('p1', f'move {idx + 1}')            # the script's literal command for this step
                tb.run_and_pay('OURS', mv, foe_role='FOE', foe_ability='pressure', surcharge=1,
                               slot=idx, pp_before=1, base_before=1, bounded_surcharge_paid=0, add_choice=False)
                if idx < 3:
                    tb.request()
            pp_map = {m: 0 for m in ROWS['venomoth']['moves']}
            if non_zero_slot:
                pp_map['psychic'] = 1
            tb.request({'active': [{'moves': [{'id': 'struggle', 'move': 'Struggle'}]}]},
                       tb.default_truth({'OURS': {'pp': pp_map}}))
            tb.turn, tb.step = 5, 4
            tb.event('run', mon=tb.actors['OURS'], move='struggle')
            # Real Showdown calls deductPP('struggle') with slot=-1, paid=0 (no real slot touched).
            tb.event('pay', mon=tb.actors['OURS'], move='struggle', amount=1, paid=0, slot=-1, base_slot=-1,
                     pp_before=None, pp_after=None, base_before=None, base_after=None, copied=False,
                     foe=tb.actors['FOE'], foe_ability='pressure', surcharge_of=[], nominal_extra=0)
            tb.line('|move|p1a: Venomoth|Struggle|p2a: Suicune')
            if real_pay_in_struggle:
                tb.event('pay', mon=tb.actors['OURS'], move='psychic', amount=1, paid=1, slot=1, base_slot=1,
                         pp_before=1, pp_after=0, base_before=1, base_after=0, copied=False,
                         foe=tb.actors['FOE'], foe_ability='pressure', surcharge_of=[], nominal_extra=0)
            tb.line('|faint|p1a: Venomoth')
            tb.request({'forceSwitch': [True]}, tb.default_truth({'OURS': {'fainted': True, 'active': False, 'pp': pp_map}}))
            return tb

        self.assertTrue(_reach('STRUGGLE_PRESSURE', make())['reached'])
        self.assertFalse(_reach('STRUGGLE_PRESSURE', make(non_zero_slot=True))['reached'])
        self.assertFalse(_reach('STRUGGLE_PRESSURE', make(real_pay_in_struggle=True))['reached'])

    def test_struggle_choiceband_positive_and_near_misses(self):
        def make(*, all_zero=False, real_pay_in_struggle=False, unlocked_other=False):
            tb = TraceBuilder({'OURS': 'charizard', 'FOE': 'blastoise'}, move='earthquake')
            tb.request()
            tb.run_and_pay('OURS', 'earthquake', foe_role='FOE', surcharge=0, slot=0, pp_before=1, base_before=1)
            pp_map = {m: 0 for m in ROWS['charizard']['moves']} if all_zero else {'earthquake': 0}
            cur = [[m, pp_map.get(m, 16), 16, (False if (m == 'earthquake' or unlocked_other) else True)]
                   for m in ROWS['charizard']['moves']]
            tb.request({'active': [{'moves': [{'id': 'struggle', 'move': 'Struggle'}]}]},
                       tb.default_truth({'OURS': {'pp': pp_map, 'current': cur}}))
            tb.turn, tb.step = 2, 1
            tb.event('run', mon=tb.actors['OURS'], move='struggle')
            tb.event('pay', mon=tb.actors['OURS'], move='struggle', amount=1, paid=0, slot=-1, base_slot=-1,
                     pp_before=None, pp_after=None, base_before=None, base_after=None, copied=False,
                     foe=tb.actors['FOE'], foe_ability='torrent', surcharge_of=[], nominal_extra=0)
            tb.line('|move|p1a: Charizard|Struggle|p2a: Blastoise')
            if real_pay_in_struggle:
                tb.event('pay', mon=tb.actors['OURS'], move='earthquake', amount=1, paid=1, slot=0, base_slot=0,
                         pp_before=1, pp_after=0, base_before=1, base_after=0, copied=False,
                         foe=tb.actors['FOE'], foe_ability='torrent', surcharge_of=[], nominal_extra=0)
            tb.line('|faint|p1a: Charizard')
            tb.request({'forceSwitch': [True]}, tb.default_truth({'OURS': {'fainted': True, 'active': False, 'pp': pp_map}}))
            return tb

        self.assertTrue(_reach('STRUGGLE_CHOICEBAND', make())['reached'])
        self.assertFalse(_reach('STRUGGLE_CHOICEBAND', make(all_zero=True))['reached'])
        self.assertFalse(_reach('STRUGGLE_CHOICEBAND', make(unlocked_other=True))['reached'])
        self.assertFalse(_reach('STRUGGLE_CHOICEBAND', make(real_pay_in_struggle=True))['reached'])


class ExtraNearMissAndReentryTests(unittest.TestCase):
    def test_near_miss_wrong_actor_by_member_same_species_name(self):
        tb = _simple_paid_faint('PRESSURE_FOE_HOLDER', 'venomoth', 'suicune', 'psychic', surcharge=1)
        for e in tb.events:
            if e.get('mon') and e['mon']['side'] == 'p1':
                e['mon'] = {'side': 'p1', 'member': 1, 'name': 'Venomoth'}
            if e.get('user') and e['user']['side'] == 'p1':
                e['user'] = {'side': 'p1', 'member': 1, 'name': 'Venomoth'}
        self.assertFalse(_reach('PRESSURE_FOE_HOLDER', tb)['reached'])

    def test_near_miss_wrong_choice_slot_binding(self):
        # A choice whose slot disagrees with its trace command is a trace inconsistency: refused, never reached.
        tb = _simple_paid_faint('PRESSURE_FOE_HOLDER', 'venomoth', 'suicune', 'psychic', surcharge=1)
        tb.choices[0]['slot'] = 2
        with self.assertRaises(SIM.TraceError):
            _reach('PRESSURE_FOE_HOLDER', tb)

    def test_near_miss_missing_reconstruction_request(self):
        tb = TraceBuilder({'OURS': 'venomoth', 'FOE': 'suicune'}, move='psychic')
        tb.request()
        tb.run_and_pay('OURS', 'psychic', surcharge=1)
        tb.line('|faint|p1a: Venomoth')
        self.assertFalse(_reach('PRESSURE_FOE_HOLDER', tb)['reached'])

    def test_reentry_positive_and_near_miss_drag(self):
        def make(*, drag_out=False):
            tb = TraceBuilder({'OURS': 'venomoth', 'OURS2': 'venusaur', 'FOE': 'suicune'}, move='hiddenpowerfire')
            tb.request()
            tb.run_and_pay('OURS', 'hiddenpowerfire', foe_role='FOE', surcharge=1, pp_before=16, base_before=16)
            tb.request({}, tb.default_truth({'OURS': {'active': True, 'pp': {'hiddenpowerfire': 14}}}))
            tb.turn, tb.step = 2, 1
            if drag_out:
                tb.line('|drag|p1a: Venusaur|')
            else:
                tb.choice('p1', 'switch 2')
                tb.line('|switch|p1a: Venusaur|')
            tb.request({}, tb.default_truth({'OURS': {'active': False, 'pp': {'hiddenpowerfire': 14}}, 'OURS2': {'active': True}}))
            tb.turn, tb.step = 3, 2
            tb.choice('p1', 'switch 2')
            tb.line('|switch|p1a: Venomoth|')
            tb.request({}, tb.default_truth({'OURS': {'active': True, 'pp': {'hiddenpowerfire': 14}}, 'OURS2': {'active': False}}))
            tb.turn, tb.step = 4, 3
            tb.run_and_pay('OURS', 'hiddenpowerfire', foe_role='FOE', surcharge=1, pp_before=14, base_before=14)
            tb.line('|faint|p1a: Venomoth')
            tb.request({'forceSwitch': [True]}, tb.default_truth({'OURS': {'active': False, 'fainted': True, 'pp': {'hiddenpowerfire': 12}}}))
            return tb

        self.assertTrue(_reach('REENTRY_PRESSURE', make())['reached'])
        self.assertFalse(_reach('REENTRY_PRESSURE', make(drag_out=True))['reached'])

    def test_solarbeam_charge_interrupted_and_sun_pressure(self):
        tb_int = TraceBuilder({'OURS': 'victreebel', 'FOE': 'suicune'}, move='solarbeam')
        tb_int.request()
        tb_int.run_and_pay('OURS', 'solarbeam', foe_role='FOE', surcharge=1)
        tb_int.line('|-prepare|p1a: Victreebel|Solar Beam|p2a: Suicune')
        tb_int.line('|faint|p1a: Victreebel')
        tb_int.request({'forceSwitch': [True]}, tb_int.default_truth({'OURS': {'fainted': True, 'active': False}}))
        self.assertTrue(_reach('SOLARBEAM_CHARGE_INTERRUPTED_PRESSURE', tb_int)['reached'])

        tb_sun = TraceBuilder({'OURS': 'victreebel', 'FOE': 'groudon', 'FOE2': 'suicune'}, move='solarbeam')
        tb_sun.line('|-weather|SunnyDay|[from] ability: Drought|[of] p2a: Groudon')
        tb_sun.request()
        tb_sun.line('|switch|p2a: Suicune|')
        tb_sun.run_and_pay('OURS', 'solarbeam', foe_role='FOE2', foe_ability='pressure', surcharge=1)
        tb_sun.line('|-prepare|p1a: Victreebel|Solar Beam')
        tb_sun.line('|-anim|p1a: Victreebel|Solar Beam|p2a: Suicune')
        tb_sun.line('|faint|p1a: Victreebel')
        tb_sun.request({'forceSwitch': [True]}, tb_sun.default_truth({'OURS': {'fainted': True, 'active': False}}, foe_role='FOE2'))
        self.assertTrue(_reach('SOLARBEAM_SUN_PRESSURE', tb_sun)['reached'])


if __name__ == '__main__':
    unittest.main()
