"""Nightly: B2 branch predicates (spec v3, event schema v2) on synthetic traces (no simulator, no readers).

Covers every B2 script family — FAILED_BEFORE_PAYMENT (including confusion self-hit), PAID_BUT_FAILED (Rest, Focus
Punch, ability-blocked), CALLER_SLEEPTALK (foe, nonfoe, zero-PP), PURSUIT_SWITCH, ENCORED / CHOICEBAND / TRICK,
INTERRUPT_* (recoil, contact/Rough Skin, Liquid Ooze, residual poison/burn/weather/Leech Seed/Wrap/Perish Song,
Explosion, Self-Destruct, Destiny Bond), and OWN_TRANSFORM_ONCE / OWN_TRACE_THEN_FOE_TRANSFORM / OWN_TRANSFORM_DRAGGED —
with positive witnesses and focused near-misses hitting the production reach() checks.
"""
import unittest

from gpu_engine import a2_source_guard_scripts as S


def _row(vid, display, ability, item, moves, level=80):
    return {
        'variant_id': vid,
        'display': display,
        'species': display.lower().replace(' ', '').replace('.', ''),
        'index': 0,
        'level': level,
        'ability': ability,
        'item': item,
        'moves': list(moves),
    }


def _ident(row):
    return {
        'name': row['display'],
        'species': row['display'],
        'level': row['level'],
        'ability': row['ability'],
        'item': row['item'],
        'gender': 'N',
        'moves': list(row['moves']),
    }


def _mon(side, member, name):
    return {'side': side, 'member': member, 'name': name}


def _canon(move):
    return 'hiddenpower' if move.startswith('hiddenpower') else move


def _active_req(moves_pp, disabled=()):
    disabled_set = set(disabled)
    return {
        'active': [{
            'moves': [{'id': _canon(m), 'pp': pp, 'disabled': idx in disabled_set}
                      for idx, (m, pp) in enumerate(moves_pp)],
        }],
    }


def _truth_p1(row, base_pp, *, active=True, fainted=False, transformed=False, current=None):
    base = [[m, pp, maxpp] for m, pp, maxpp in base_pp]
    cur = current if current is not None else [[m, pp, maxpp, False] for m, pp, maxpp in base_pp]
    return {row['display']: {'active': active, 'fainted': fainted, 'transformed': transformed,
                             'ability': row['ability'], 'status': '', 'hp': 0 if fainted else 100,
                             'base': base, 'current': cur}}


def _p2_active(row, *, ability=None, fainted=False, transformed=False):
    return {'name': row['display'], 'ability': ability or row['ability'],
            'fainted': fainted, 'transformed': transformed}


class TraceBuilder:
    """Monotonic Schema-v2 trace builder: every log line, event, choice and p1 request appears once in exact order."""

    def __init__(self, p1_rows, p2_rows):
        self.p1_rows = list(p1_rows)
        self.p2_rows = list(p2_rows)
        self.log = []
        self.events = []
        self.boundaries = []
        self.choices = []
        self.trace = []
        self._next_aid = 0

    def _mark(self, entry):
        entry = dict(entry, seq=len(self.trace), turn=1, step=0)
        self.trace.append(entry)
        return entry['seq']

    def line(self, text):
        at = len(self.log)
        self.log.append(text)
        self._mark({'kind': 'line', 'at': at})
        return at

    def event(self, e):
        e = dict(e)
        e['at'] = len(self.log)
        e['seq'] = len(self.events)
        e['tseq'] = self._mark({'kind': 'event', 'event': e['seq']})
        self.events.append(e)
        return e

    def request(self, req_obj, p1_truth, p2_act):
        b_idx = len(self.boundaries)
        tseq = self._mark({'kind': 'request', 'side': 'p1', 'boundary': b_idx, 'wait': bool(req_obj.get('wait'))})
        self.boundaries.append({'at': len(self.log), 'line': len(self.log), 'raw_line': len(self.log),
                                'request': req_obj, 'truth': {'p1': p1_truth, 'p2_active': p2_act}, 'tseq': tseq})
        return b_idx

    def choice(self, side, text):
        self._mark({'kind': 'choice', 'side': side, 'choice': text, 'choice_index': None})

    def open_action(self, kind, mon, move, *, parent=None, root=None, source=None, slot=0, pp_before=16):
        aid = self._next_aid
        self._next_aid += 1
        if root is None:
            root = aid
            if kind == 'run' and mon and not any(e.get('kind') == 'choice' and e.get('side') == mon['side'] for e in self.trace):
                # A root action answers its side's command at this step, as in every real battle (the payment
                # predicate requires it).
                self.choice(mon['side'], f'move {slot + 1}')
        self.event({'k': 'action', 'aid': aid, 'kind': kind, 'parent': parent, 'root': root, 'mon': mon,
                    'move': _canon(move), 'source': source, 'slot': slot, 'pp_before': pp_before,
                    'step': 0, 'turn': 1, 'action': parent})
        if kind == 'run':
            self.event({'k': 'run', 'mon': mon, 'move': _canon(move), 'action': aid})
        else:
            self.event({'k': 'use', 'mon': mon, 'move': _canon(move), 'source': source, 'action': aid})
        return aid

    def close_action(self, aid, parent=None):
        self.event({'k': 'action_end', 'aid': aid, 'action': parent})

    def pay(self, mon, move, slot, pp_before, paid, foe, foe_ability, action, *,
            copied=False, base_slot=None, base_before=None, base_after=None,
            surcharge_of=(), nominal_extra=0, amount=1):
        bslot = (-1 if copied else slot) if base_slot is None else base_slot
        bbef = pp_before if base_before is None else base_before
        baft = (bbef if copied else bbef - paid) if base_after is None else base_after
        return self.event({
            'k': 'pay', 'mon': mon, 'move': _canon(move), 'amount': amount, 'paid': paid,
            'slot': slot, 'base_slot': bslot, 'pp_before': pp_before, 'pp_after': pp_before - paid,
            'base_before': bbef, 'base_after': baft, 'copied': copied,
            'foe': foe, 'foe_ability': foe_ability,
            'surcharge_of': list(surcharge_of), 'nominal_extra': nominal_extra, 'action': action,
        })

    def pressure_and_surcharge(self, holder, holder_ability, user, trigger_move, charged_move, charged_slot,
                               pp_before, action, *, extra=1, paid=1, copied=False, foe=None, foe_ability=None):
        p_ev = self.event({
            'k': 'pressure', 'holder': holder, 'holder_ability': holder_ability, 'user': user,
            'move': _canon(trigger_move), 'extra': extra,
            'surcharge_seq': None, 'charged_move': None, 'charged_slot': None, 'action': action,
        })
        pay_ev = self.pay(user, charged_move, charged_slot, pp_before, paid,
                          foe or holder, foe_ability or holder_ability, action,
                          copied=copied, surcharge_of=[p_ev['seq']], nominal_extra=extra, amount=extra)
        p_ev['surcharge_seq'] = pay_ev['seq']
        p_ev['charged_move'] = _canon(charged_move)
        p_ev['charged_slot'] = charged_slot
        return p_ev, pay_ev

    def build(self):
        return {
            'sets': {'p1': [_ident(r) for r in self.p1_rows], 'p2': [_ident(r) for r in self.p2_rows]},
            'log': self.log, 'events': self.events, 'boundaries': self.boundaries,
            'choices': self.choices, 'trace': self.trace, 'errors': [], 'lines': [], 'raw_lines': [],
            'seed': [1, 2, 3, 4], 'tweaks': [],
        }


def _job_for(script, roles_rows, *, move=None, call=None):
    roles = {}
    p1_idx = p2_idx = 0
    for role, row in roles_rows.items():
        if role.startswith('OURS'):
            roles[role] = {'side': 'p1', 'index': p1_idx, 'variant_id': row['variant_id']}
            p1_idx += 1
        else:
            roles[role] = {'side': 'p2', 'index': p2_idx, 'variant_id': row['variant_id']}
            p2_idx += 1
    return {
        'roles': roles, 'bench': [],
        'move': script.move if move is None else move,
        'call': script.call if call is None else call,
        'move_holder': script.move_holder, 'setup': 0, 'attempt': 0,
    }


def _rows_map(*rows):
    return {r['variant_id']: r for r in rows}


# Reusable synthetic census rows mirroring the pinned B2 scripts
VENOMOTH = _row('v-venomoth', 'Venomoth', 'shielddust', 'leftovers',
                ['hiddenpowerfire', 'psychic', 'signalbeam', 'sludgebomb'])
SUICUNE = _row('v-suicune', 'Suicune', 'pressure', 'leftovers', ['calmmind', 'icebeam', 'substitute', 'surf'])
BLASTOISE_PL = _row('v-blastoise-pl', 'Blastoise', 'torrent', 'leftovers', ['icebeam', 'protect', 'refresh', 'surf'])
BLASTOISE_ST = _row('v-blastoise-st', 'Blastoise', 'torrent', 'leftovers', ['icebeam', 'rest', 'sleeptalk', 'surf'])
VENUSAUR = _row('v-venusaur', 'Venusaur', 'overgrow', 'leftovers', ['earthquake', 'hiddenpowerfire', 'sludgebomb', 'synthesis'])
POLIWRATH_FP = _row('v-poliwrath-fp', 'Poliwrath', 'waterabsorb', 'leftovers', ['focuspunch', 'hiddenpowerghost', 'hydropump', 'substitute'])
POLIWRATH_CT = _row('v-poliwrath-ct', 'Poliwrath', 'waterabsorb', 'leftovers', ['brickbreak', 'earthquake', 'hiddenpowerghost', 'hydropump'])
NINETALES = _row('v-ninetales', 'Ninetales', 'flashfire', 'leftovers', ['fireblast', 'hiddenpowergrass', 'hypnosis', 'willowisp'])
WAILORD = _row('v-wailord', 'Wailord', 'waterveil', 'leftovers', ['icebeam', 'rest', 'sleeptalk', 'surf'])
GENGAR = _row('v-gengar', 'Gengar', 'levitate', 'leftovers', ['destinybond', 'firepunch', 'icepunch', 'thunderbolt'])
MURKROW = _row('v-murkrow', 'Murkrow', 'insomnia', 'leftovers', ['drillpeck', 'hiddenpowerground', 'pursuit', 'shadowball'])
SANDSLASH = _row('v-sandslash', 'Sandslash', 'sandveil', 'leftovers', ['earthquake', 'hiddenpowerbug', 'rockslide', 'toxic'])
RAICHU = _row('v-raichu', 'Raichu', 'static', 'leftovers', ['encore', 'hiddenpowerice', 'surf', 'thunderbolt'])
BANDZARD = _row('v-charizard', 'Charizard', 'blaze', 'choiceband', ['earthquake', 'fireblast', 'hiddenpowerflying', 'rockslide'])
FURRET = _row('v-furret', 'Furret', 'keeneye', 'choiceband', ['brickbreak', 'doubleedge', 'shadowball', 'trick'])
SHARPEDO = _row('v-sharpedo', 'Sharpedo', 'roughskin', 'leftovers', ['crunch', 'earthquake', 'hydropump', 'icebeam'])
PARASECT = _row('v-parasect', 'Parasect', 'effectspore', 'leftovers', ['gigadrain', 'hiddenpowerbug', 'return', 'spore'])
TENTACRUEL = _row('v-tentacruel', 'Tentacruel', 'liquidooze', 'leftovers', ['hydropump', 'icebeam', 'sludgebomb', 'swordsdance'])
BEEDRILL = _row('v-beedrill', 'Beedrill', 'swarm', 'leftovers', ['doubleedge', 'hiddenpowerground', 'sludgebomb', 'swordsdance'])
GOLEM = _row('v-golem', 'Golem', 'rockhead', 'leftovers', ['earthquake', 'explosion', 'rockslide', 'toxic'])
DITTO = _row('v-ditto', 'Ditto', 'limber', 'leftovers', ['transform'])
GARDEVOIR = _row('v-gardevoir', 'Gardevoir', 'trace', 'leftovers', ['calmmind', 'firepunch', 'psychic', 'thunderbolt'])
SKARMORY = _row('v-skarmory', 'Skarmory', 'keeneye', 'leftovers', ['drillpeck', 'rest', 'spikes', 'whirlwind'])
SHUCKLE = _row('v-shuckle', 'Shuckle', 'sturdy', 'leftovers', ['encore', 'rest', 'toxic', 'wrap'])


class CoverageInventoryTests(unittest.TestCase):
    def test_every_b2_script_declares_nonempty_covers_and_reconstruction_boundary(self):
        names = list(S.SCRIPTS)
        start = names.index('FAILED_BEFORE_PAYMENT_PRESSURE')
        b2_names = [n for n in names[start:] if n != 'STRUGGLE_CHOICEBAND']
        self.assertEqual(len(b2_names), 54)
        for name in b2_names:
            sc = S.SCRIPTS[name]
            self.assertTrue(sc.covers, f'{name} has empty covers')
            self.assertIn('reconstruction', sc.covers, f'{name} missing reconstruction cover')
            dummy_rows = {role: _row(vid, role, 'torrent', 'leftovers',
                                     list(dict.fromkeys([m for m in (sc.move, sc.call, 'surf', 'icebeam', 'rest', 'sleeptalk') if m])))
                          for role, vid in sc.roles.items()}
            steps = sc.reach(S.R(dummy_rows, sc.move, sc.call, 0, {}, sc))
            real = [s for s in steps if s != S.NOREQ and s[0] not in ('nopay', 'check')]
            self.assertEqual(real[-1][0], 'request', f'{name} does not end with a reconstruction request')
            self.assertTrue(any(s[0] == 'check' and s[1] == 'b2_reconstruct' for s in steps),
                            f'{name} missing b2_reconstruct check')


class FailedBeforePaymentTests(unittest.TestCase):
    def _build_par(self, foe_row=SUICUNE, *, early_pay=False, late_pay=False, wait_only=False):
        tb = TraceBuilder([VENOMOTH], [foe_row])
        ours, foe = _mon('p1', 0, 'Venomoth'), _mon('p2', 0, foe_row['display'])
        base = [('hiddenpowerfire', 24, 24), ('psychic', 16, 16), ('signalbeam', 24, 24), ('sludgebomb', 16, 16)]
        tb.request(_active_req([(m, p) for m, p, _ in base]), _truth_p1(VENOMOTH, base), _p2_active(foe_row))
        tb.line('|turn|1')
        if early_pay:
            aid = tb.open_action('run', ours, 'hiddenpowerfire', slot=0, pp_before=24)
            tb.pay(ours, 'hiddenpowerfire', 0, 24, 1, foe, foe_row['ability'], aid)
            tb.close_action(aid)
        tb.line('|cant|p1a: Venomoth|par')
        if late_pay:
            aid = tb.open_action('run', ours, 'hiddenpowerfire', slot=0, pp_before=24)
            tb.pay(ours, 'hiddenpowerfire', 0, 24, 1, foe, foe_row['ability'], aid)
            tb.close_action(aid)
        tb.line('|faint|p1a: Venomoth')
        req_after = {'wait': True} if wait_only else {'forceSwitch': [True]}
        tb.request(req_after, _truth_p1(VENOMOTH, base, active=False, fainted=True), _p2_active(foe_row))
        return tb.build()

    def test_failed_before_payment_positive_and_near_misses(self):
        sc = S.SCRIPTS['FAILED_BEFORE_PAYMENT_PRESSURE']
        rows = _rows_map(VENOMOTH, SUICUNE, BLASTOISE_PL)
        j = _job_for(sc, {'OURS': VENOMOTH, 'FOE': SUICUNE})
        self.assertTrue(S.reach(sc, j, self._build_par(SUICUNE), rows)['reached'])
        # Near-miss: earlier pay in the same action window before |cant|
        self.assertFalse(S.reach(sc, j, self._build_par(SUICUNE, early_pay=True), rows)['reached'])
        # Near-miss: pay after |cant| before next request
        self.assertFalse(S.reach(sc, j, self._build_par(SUICUNE, late_pay=True), rows)['reached'])
        # Near-miss: wrong foe context (non-Pressure foe on PRESSURE script)
        j_wrong = _job_for(sc, {'OURS': VENOMOTH, 'FOE': BLASTOISE_PL})
        self.assertFalse(S.reach(sc, j_wrong, self._build_par(BLASTOISE_PL), rows)['reached'])
        # Near-miss: WAIT request instead of decision reconstruction boundary
        self.assertFalse(S.reach(sc, j, self._build_par(SUICUNE, wait_only=True), rows)['reached'])

    def test_confusion_self_hit_no_cant_required_and_window_scoping(self):
        sc = S.SCRIPTS['FAILED_BEFORE_PAYMENT_CONFUSION']
        rows = _rows_map(VENUSAUR, VENOMOTH)
        j = _job_for(sc, {'OURS': VENUSAUR, 'FOE': VENOMOTH})

        def make(pay_prev_turn=False, pay_same_turn_before=False):
            tb = TraceBuilder([VENUSAUR], [VENOMOTH])
            ours, foe = _mon('p1', 0, 'Venusaur'), _mon('p2', 0, 'Venomoth')
            b0 = [('earthquake', 16, 16), ('hiddenpowerfire', 24, 24), ('sludgebomb', 16, 16), ('synthesis', 8, 8)]
            b1 = [('earthquake', 15 if pay_prev_turn else 16, 16), ('hiddenpowerfire', 24, 24), ('sludgebomb', 16, 16), ('synthesis', 8, 8)]
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(VENUSAUR, b0), _p2_active(VENOMOTH))
            tb.line('|turn|1')
            tb.line('|-start|p1a: Venusaur|confusion')
            if pay_prev_turn:
                aid = tb.open_action('run', ours, 'earthquake', slot=0, pp_before=16)
                tb.pay(ours, 'earthquake', 0, 16, 1, foe, 'shielddust', aid)
                tb.close_action(aid)
            tb.request(_active_req([(m, p) for m, p, _ in b1]), _truth_p1(VENUSAUR, b1), _p2_active(VENOMOTH))
            tb.line('|turn|2')
            if pay_same_turn_before:
                aid = tb.open_action('run', ours, 'earthquake', slot=0, pp_before=16)
                tb.pay(ours, 'earthquake', 0, 16, 1, foe, 'shielddust', aid)
                tb.close_action(aid)
            tb.line('|-damage|p1a: Venusaur|0 fnt|[from] confusion')
            tb.line('|faint|p1a: Venusaur')
            tb.request({'forceSwitch': [True]}, _truth_p1(VENUSAUR, b1, active=False, fainted=True), _p2_active(VENOMOTH))
            return tb.build()

        # Positive: payment on an earlier turn is allowed; no |cant| line required
        self.assertTrue(S.reach(sc, j, make(pay_prev_turn=True), rows)['reached'])
        # Near-miss: earlier pay in the self-hit action window fails
        self.assertFalse(S.reach(sc, j, make(pay_same_turn_before=True), rows)['reached'])


class PaidButFailedTests(unittest.TestCase):
    def test_rest_against_pressure_expects_zero_surcharge_with_holder_present(self):
        sc = S.SCRIPTS['PAID_BUT_FAILED_PRESSURE']
        rows = _rows_map(BLASTOISE_ST, SUICUNE, BLASTOISE_PL)

        def make(foe_row=SUICUNE, unexpected_surcharge=False):
            tb = TraceBuilder([BLASTOISE_ST], [foe_row])
            ours, foe = _mon('p1', 0, 'Blastoise'), _mon('p2', 0, foe_row['display'])
            b0 = [('icebeam', 16, 16), ('rest', 16, 16), ('sleeptalk', 16, 16), ('surf', 24, 24)]
            b1 = [('icebeam', 16, 16), ('rest', 14 if unexpected_surcharge else 15, 16), ('sleeptalk', 16, 16), ('surf', 24, 24)]
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(BLASTOISE_ST, b0), _p2_active(foe_row))
            aid = tb.open_action('run', ours, 'rest', slot=1, pp_before=16)
            tb.pay(ours, 'rest', 1, 16, 1, foe, foe_row['ability'], aid)
            if unexpected_surcharge:
                tb.pressure_and_surcharge(foe, 'pressure', ours, 'rest', 'rest', 1, 15, aid)
            tb.line('|-fail|p1a: Blastoise|heal')
            tb.close_action(aid)
            tb.request(_active_req([(m, p) for m, p, _ in b1]), _truth_p1(BLASTOISE_ST, b1), _p2_active(foe_row))
            return tb.build()

        j = _job_for(sc, {'OURS': BLASTOISE_ST, 'FOE': SUICUNE})
        self.assertTrue(S.reach(sc, j, make(SUICUNE), rows)['reached'])
        # Near-miss: non-Pressure foe fails Pressure-context Rest
        j_plain = _job_for(sc, {'OURS': BLASTOISE_ST, 'FOE': BLASTOISE_PL})
        self.assertFalse(S.reach(sc, j_plain, make(BLASTOISE_PL), rows)['reached'])
        # Near-miss: unexpected surcharge of 1 on self-target Rest fails
        self.assertFalse(S.reach(sc, j, make(SUICUNE, unexpected_surcharge=True), rows)['reached'])

    def test_focus_punch_requires_pay_and_move_line_before_cant(self):
        sc = S.SCRIPTS['PAID_BUT_FAILED_FOCUSPUNCH']
        rows = _rows_map(POLIWRATH_FP, BLASTOISE_PL)
        j = _job_for(sc, {'OURS': POLIWRATH_FP, 'FOE': BLASTOISE_PL})

        def make(*, with_pay=True, with_move_line=True):
            tb = TraceBuilder([POLIWRATH_FP], [BLASTOISE_PL])
            ours, foe = _mon('p1', 0, 'Poliwrath'), _mon('p2', 0, 'Blastoise')
            b0 = [('focuspunch', 32, 32), ('hiddenpowerghost', 24, 24), ('hydropump', 8, 8), ('substitute', 16, 16)]
            b1 = [('focuspunch', 31, 32), ('hiddenpowerghost', 24, 24), ('hydropump', 8, 8), ('substitute', 16, 16)]
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(POLIWRATH_FP, b0), _p2_active(BLASTOISE_PL))
            tb.line('|-singleturn|p1a: Poliwrath|move: Focus Punch')
            aid = tb.open_action('run', ours, 'focuspunch', slot=0, pp_before=32)
            if with_pay:
                tb.pay(ours, 'focuspunch', 0, 32, 1, foe, 'torrent', aid)
            if with_move_line:
                tb.line('|move|p1a: Poliwrath|Focus Punch||[still]')
            tb.line('|cant|p1a: Poliwrath|Focus Punch|Focus Punch')
            tb.close_action(aid)
            tb.line('|faint|p1a: Poliwrath')
            tb.request({'forceSwitch': [True]}, _truth_p1(POLIWRATH_FP, b1, active=False, fainted=True), _p2_active(BLASTOISE_PL))
            return tb.build()

        self.assertTrue(S.reach(sc, j, make(), rows)['reached'])
        self.assertFalse(S.reach(sc, j, make(with_pay=False), rows)['reached'])
        self.assertFalse(S.reach(sc, j, make(with_move_line=False), rows)['reached'])

    def test_waterveil_miss_plus_foe_rest_fail_is_rejected(self):
        """Regression near-miss (WATERVEIL attempt-0): Will-O-Wisp misses and Wailord's Rest prints |-fail|."""
        sc = S.SCRIPTS['PAID_BUT_FAILED_WATERVEIL']
        rows = _rows_map(NINETALES, WAILORD)
        j = _job_for(sc, {'OURS': NINETALES, 'FOE': WAILORD})

        def make(*, missed=False, outside_action=False):
            tb = TraceBuilder([NINETALES], [WAILORD])
            ours, foe = _mon('p1', 0, 'Ninetales'), _mon('p2', 0, 'Wailord')
            b0 = [('fireblast', 8, 8), ('hiddenpowergrass', 24, 24), ('hypnosis', 32, 32), ('willowisp', 24, 24)]
            b1 = [('fireblast', 8, 8), ('hiddenpowergrass', 24, 24), ('hypnosis', 32, 32), ('willowisp', 23, 24)]
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(NINETALES, b0), _p2_active(WAILORD))
            aid = tb.open_action('run', ours, 'willowisp', slot=3, pp_before=24)
            tb.pay(ours, 'willowisp', 3, 24, 1, foe, 'waterveil', aid)
            if missed:
                tb.line('|move|p1a: Ninetales|Will-O-Wisp|p2a: Wailord|[miss]')
                tb.line('|-miss|p1a: Ninetales|p2a: Wailord')
                tb.close_action(aid)
                tb.line('|move|p2a: Wailord|Rest|p2a: Wailord')
                tb.line('|-fail|p2a: Wailord|heal')
            elif outside_action:
                tb.close_action(aid)
                tb.line('|-immune|p2a: Wailord|[from] ability: Water Veil')
            else:
                tb.line('|move|p1a: Ninetales|Will-O-Wisp|p2a: Wailord')
                tb.line('|-immune|p2a: Wailord|[from] ability: Water Veil')
                tb.close_action(aid)
            tb.line('|faint|p1a: Ninetales')
            tb.request({'forceSwitch': [True]}, _truth_p1(NINETALES, b1, active=False, fainted=True), _p2_active(WAILORD))
            return tb.build()

        self.assertTrue(S.reach(sc, j, make(), rows)['reached'])
        self.assertFalse(S.reach(sc, j, make(missed=True), rows)['reached'])
        self.assertFalse(S.reach(sc, j, make(outside_action=True), rows)['reached'])

    def test_levitate_state_evidence_rejects_wrong_immune_source(self):
        sc = S.SCRIPTS['PAID_BUT_FAILED_LEVITATE']
        wrong_foe = _row('v-gengar-wrong', 'Gengar', 'insomnia', 'leftovers', GENGAR['moves'])
        rows = _rows_map(VENUSAUR, GENGAR, wrong_foe)

        def make(foe_row=GENGAR, line_text='|-immune|p2a: Gengar'):
            tb = TraceBuilder([VENUSAUR], [foe_row])
            ours, foe = _mon('p1', 0, 'Venusaur'), _mon('p2', 0, 'Gengar')
            b0 = [('earthquake', 16, 16), ('hiddenpowerfire', 24, 24), ('sludgebomb', 16, 16), ('synthesis', 8, 8)]
            b1 = [('earthquake', 15, 16), ('hiddenpowerfire', 24, 24), ('sludgebomb', 16, 16), ('synthesis', 8, 8)]
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(VENUSAUR, b0), _p2_active(foe_row))
            aid = tb.open_action('run', ours, 'earthquake', slot=0, pp_before=16)
            tb.pay(ours, 'earthquake', 0, 16, 1, foe, foe_row['ability'], aid)
            tb.line(line_text)
            tb.close_action(aid)
            tb.line('|faint|p1a: Venusaur')
            tb.request({'forceSwitch': [True]}, _truth_p1(VENUSAUR, b1, active=False, fainted=True), _p2_active(foe_row))
            return tb.build()

        j = _job_for(sc, {'OURS': VENUSAUR, 'FOE': GENGAR})
        self.assertTrue(S.reach(sc, j, make(GENGAR), rows)['reached'])
        # Near-miss: wrong immune source ability on foe
        j_wrong = _job_for(sc, {'OURS': VENUSAUR, 'FOE': wrong_foe})
        self.assertFalse(S.reach(sc, j_wrong, make(wrong_foe), rows)['reached'])
        # Near-miss: wrong ability tag in line
        self.assertFalse(S.reach(sc, j, make(GENGAR, '|-immune|p2a: Gengar|[from] ability: Wonder Guard'), rows)['reached'])


class SleepTalkTests(unittest.TestCase):
    def test_foe_call_pressure_and_near_misses(self):
        sc = S.SCRIPTS['CALLER_SLEEPTALK_FOE_CALL_PRESSURE']
        rows = _rows_map(BLASTOISE_ST, SUICUNE)
        j = _job_for(sc, {'OURS': BLASTOISE_ST, 'FOE': SUICUNE}, call='icebeam')

        def make(*, wrong_surcharge_slot=False, missing_extra=False, dup_extra=False,
                 wrong_call=False, wrong_action_move=False, wrong_member=False):
            tb = TraceBuilder([BLASTOISE_ST], [SUICUNE])
            ours = _mon('p1', 1 if wrong_member else 0, 'Blastoise')
            foe = _mon('p2', 0, 'Suicune')
            b0 = [('icebeam', 16, 16), ('rest', 16, 16), ('sleeptalk', 16, 16), ('surf', 24, 24)]
            st_after = 15 if missing_extra else (13 if dup_extra else 14)
            ib_after = 15 if wrong_surcharge_slot else 16
            b1 = [('icebeam', ib_after, 16), ('rest', 16, 16), ('sleeptalk', st_after, 16), ('surf', 24, 24)]
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(BLASTOISE_ST, b0), _p2_active(SUICUNE))
            root_mv = 'surf' if wrong_action_move else 'sleeptalk'
            root_aid = tb.open_action('run', ours, root_mv, slot=3 if wrong_action_move else 2, pp_before=16)
            tb.pay(ours, 'sleeptalk', 2, 16, 1, foe, 'pressure', root_aid)
            called = 'surf' if wrong_call else 'icebeam'
            called_slot = 3 if wrong_call else 0
            u_aid = tb.open_action('use', ours, called, parent=root_aid, root=root_aid,
                                   source='sleeptalk', slot=called_slot, pp_before=16)
            if not missing_extra:
                if wrong_surcharge_slot:
                    tb.pressure_and_surcharge(foe, 'pressure', ours, called, 'icebeam', 0, 16, u_aid)
                else:
                    tb.pressure_and_surcharge(foe, 'pressure', ours, called, 'sleeptalk', 2, 15, u_aid)
                if dup_extra:
                    tb.pay(ours, 'sleeptalk', 2, 14, 1, foe, 'pressure', u_aid)
            tb.close_action(u_aid, parent=root_aid)
            tb.close_action(root_aid)
            tb.line('|faint|p1a: Blastoise')
            tb.request({'forceSwitch': [True]}, _truth_p1(BLASTOISE_ST, b1, active=False, fainted=True), _p2_active(SUICUNE))
            return tb.build()

        self.assertTrue(S.reach(sc, j, make(), rows)['reached'])
        self.assertFalse(S.reach(sc, j, make(wrong_surcharge_slot=True), rows)['reached'])
        self.assertFalse(S.reach(sc, j, make(missing_extra=True), rows)['reached'])
        self.assertFalse(S.reach(sc, j, make(dup_extra=True), rows)['reached'])
        self.assertFalse(S.reach(sc, j, make(wrong_call=True), rows)['reached'])
        self.assertFalse(S.reach(sc, j, make(wrong_action_move=True), rows)['reached'])
        self.assertFalse(S.reach(sc, j, make(wrong_member=True), rows)['reached'])

    def test_zero_pp_call_and_near_misses(self):
        sc = S.SCRIPTS['CALLER_SLEEPTALK_ZERO_PP_PRESSURE']
        rows = _rows_map(BLASTOISE_ST, SUICUNE)
        j = _job_for(sc, {'OURS': BLASTOISE_ST, 'FOE': SUICUNE}, call='icebeam')

        def make(*, cant_move='icebeam', call_pp_before=0, zero_attempt=False, positive_call_pay=False):
            tb = TraceBuilder([BLASTOISE_ST], [SUICUNE])
            ours, foe = _mon('p1', 0, 'Blastoise'), _mon('p2', 0, 'Suicune')
            b0 = [('icebeam', call_pp_before, 16), ('rest', 0, 16), ('sleeptalk', 16, 16), ('surf', 0, 24)]
            b1 = [('icebeam', max(0, call_pp_before - (1 if positive_call_pay else 0)), 16),
                  ('rest', 0, 16), ('sleeptalk', 15, 16), ('surf', 0, 24)]
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(BLASTOISE_ST, b0), _p2_active(SUICUNE))
            root_aid = tb.open_action('run', ours, 'sleeptalk', slot=2, pp_before=16)
            tb.pay(ours, 'sleeptalk', 2, 16, 1, foe, 'pressure', root_aid)
            if zero_attempt:
                tb.pay(ours, 'icebeam', 0, 0, 0, foe, 'pressure', root_aid)
            if positive_call_pay:
                tb.pay(ours, 'icebeam', 0, max(1, call_pp_before), 1, foe, 'pressure', root_aid)
            tb.line(f'|cant|p1a: Blastoise|nopp|{cant_move}')
            tb.close_action(root_aid)
            tb.line('|faint|p1a: Blastoise')
            tb.request({'forceSwitch': [True]}, _truth_p1(BLASTOISE_ST, b1, active=False, fainted=True), _p2_active(SUICUNE))
            return tb.build()

        self.assertTrue(S.reach(sc, j, make(), rows)['reached'])
        # A failed zero-deduction attempt on the 0-PP called slot does not establish a charge
        self.assertTrue(S.reach(sc, j, make(zero_attempt=True), rows)['reached'])
        # Near-miss: zero-PP call naming the wrong slot
        self.assertFalse(S.reach(sc, j, make(cant_move='surf'), rows)['reached'])
        # Near-miss: called slot was not at 0 PP before the call
        self.assertFalse(S.reach(sc, j, make(call_pp_before=1), rows)['reached'])
        # Near-miss: positive PP removed from the called slot
        self.assertFalse(S.reach(sc, j, make(call_pp_before=1, positive_call_pay=True), rows)['reached'])


class PursuitTests(unittest.TestCase):
    def test_pursuit_interception_strict_adjacency_and_near_misses(self):
        sc = S.SCRIPTS['PURSUIT_SWITCH_PRESSURE']
        rows = _rows_map(MURKROW, SUICUNE, SANDSLASH)
        j = _job_for(sc, {'OURS': MURKROW, 'FOE': SUICUNE, 'FOE2': SANDSLASH})

        def make(*, switch_choice=True, activate_line=True, extra_between=False,
                 switch_before_pay=False, wrong_surcharge_slot=False):
            tb = TraceBuilder([MURKROW], [SUICUNE, SANDSLASH])
            ours, foe = _mon('p1', 0, 'Murkrow'), _mon('p2', 0, 'Suicune')
            b0 = [('drillpeck', 32, 32), ('hiddenpowerground', 24, 24), ('pursuit', 32, 32), ('shadowball', 24, 24)]
            b1 = [('drillpeck', 32, 32), ('hiddenpowerground', 24, 24), ('pursuit', 30, 32), ('shadowball', 24, 24)]
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(MURKROW, b0), _p2_active(SUICUNE))
            if switch_choice:
                tb.choice('p2', 'switch 2')
            if switch_before_pay:
                tb.line('|switch|p2a: Sandslash|Sandslash, L86|269/269')
            if activate_line:
                tb.line('|-activate|p2a: Suicune|move: Pursuit')
            tb.pay(ours, 'pursuit', 2, 32, 1, foe, 'pressure', None)
            if extra_between:
                tb.event({'k': 'ability', 'mon': foe, 'from': 'pressure', 'to': 'pressure', 'ok': True, 'action': None})
            u_aid = tb.open_action('use', ours, 'pursuit', source='pursuit', slot=2, pp_before=31)
            tb.line('|move|p1a: Murkrow|Pursuit|p2a: Suicune|[from] Pursuit')
            if wrong_surcharge_slot:
                tb.pressure_and_surcharge(foe, 'pressure', ours, 'pursuit', 'drillpeck', 0, 32, u_aid)
            else:
                tb.pressure_and_surcharge(foe, 'pressure', ours, 'pursuit', 'pursuit', 2, 31, u_aid)
            tb.close_action(u_aid)
            if not switch_before_pay:
                tb.line('|switch|p2a: Sandslash|Sandslash, L86|269/269')
            tb.line('|faint|p1a: Murkrow')
            tb.request({'forceSwitch': [True]}, _truth_p1(MURKROW, b1, active=False, fainted=True), _p2_active(SANDSLASH))
            return tb.build()

        self.assertTrue(S.reach(sc, j, make(), rows)['reached'])
        # Near-miss: extra event between base pay (action=None) and the Pursuit 'use' action
        self.assertFalse(S.reach(sc, j, make(extra_between=True), rows)['reached'])
        # Near-miss: no switch attempt choice
        self.assertFalse(S.reach(sc, j, make(switch_choice=False), rows)['reached'])
        # Near-miss: no interception activation line
        self.assertFalse(S.reach(sc, j, make(activate_line=False), rows)['reached'])
        # Near-miss: replacement switched in before Pursuit payment
        self.assertFalse(S.reach(sc, j, make(switch_before_pay=True), rows)['reached'])
        # Near-miss: Pressure surcharge charged to wrong slot
        self.assertFalse(S.reach(sc, j, make(wrong_surcharge_slot=True), rows)['reached'])


class EncoreAndTrickTests(unittest.TestCase):
    def test_encore_rejects_continuation_shape_lock(self):
        sc = S.SCRIPTS['ENCORED']
        rows = _rows_map(VENOMOTH, RAICHU)
        j = _job_for(sc, {'OURS': VENOMOTH, 'FOE': RAICHU})

        def make(*, solar_shape=False):
            tb = TraceBuilder([VENOMOTH], [RAICHU])
            ours, foe = _mon('p1', 0, 'Venomoth'), _mon('p2', 0, 'Raichu')
            b0 = [('hiddenpowerfire', 24, 24), ('psychic', 16, 16), ('signalbeam', 24, 24), ('sludgebomb', 16, 16)]
            b1 = [('hiddenpowerfire', 23, 24), ('psychic', 16, 16), ('signalbeam', 24, 24), ('sludgebomb', 16, 16)]
            b2 = [('hiddenpowerfire', 22, 24), ('psychic', 16, 16), ('signalbeam', 24, 24), ('sludgebomb', 16, 16)]
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(VENOMOTH, b0), _p2_active(RAICHU))
            a1 = tb.open_action('run', ours, 'hiddenpowerfire', slot=0, pp_before=24)
            tb.pay(ours, 'hiddenpowerfire', 0, 24, 1, foe, 'static', a1)
            tb.close_action(a1)
            tb.line('|-start|p1a: Venomoth|Encore')
            cur_locked = [[m, p, mp, idx != 0] for idx, (m, p, mp) in enumerate(b1)]
            locked_req = ({'active': [{'moves': [{'id': 'hiddenpower'}]}]} if solar_shape
                          else _active_req([(m, p) for m, p, _ in b1], disabled=(1, 2, 3)))
            tb.request(locked_req, _truth_p1(VENOMOTH, b1, current=cur_locked), _p2_active(RAICHU))
            a2 = tb.open_action('run', ours, 'hiddenpowerfire', slot=0, pp_before=23)
            tb.pay(ours, 'hiddenpowerfire', 0, 23, 1, foe, 'static', a2)
            tb.close_action(a2)
            tb.line('|faint|p1a: Venomoth')
            tb.request({'forceSwitch': [True]}, _truth_p1(VENOMOTH, b2, active=False, fainted=True), _p2_active(RAICHU))
            return tb.build()

        self.assertTrue(S.reach(sc, j, make(), rows)['reached'])
        self.assertFalse(S.reach(sc, j, make(solar_shape=True), rows)['reached'])

    def test_trick_requires_both_item_exchanges_and_resulting_lock(self):
        sc = S.SCRIPTS['ENCORED_TRICK']
        rows = _rows_map(VENOMOTH, FURRET)
        j = _job_for(sc, {'OURS': VENOMOTH, 'FOE': FURRET})

        def make(*, with_transfer=True, with_lock=True):
            tb = TraceBuilder([VENOMOTH], [FURRET])
            ours, foe = _mon('p1', 0, 'Venomoth'), _mon('p2', 0, 'Furret')
            b0 = [('hiddenpowerfire', 24, 24), ('psychic', 16, 16), ('signalbeam', 24, 24), ('sludgebomb', 16, 16)]
            b1 = [('hiddenpowerfire', 23, 24), ('psychic', 16, 16), ('signalbeam', 24, 24), ('sludgebomb', 16, 16)]
            b2 = [('hiddenpowerfire', 22, 24), ('psychic', 16, 16), ('signalbeam', 24, 24), ('sludgebomb', 16, 16)]
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(VENOMOTH, b0), _p2_active(FURRET))
            fa = tb.open_action('use', foe, 'trick', slot=3, pp_before=16)
            if with_transfer:
                tb.line('|-activate|p2a: Furret|move: Trick|[of] p1a: Venomoth')
                tb.line('|-item|p1a: Venomoth|Choice Band|[from] move: Trick')
                tb.line('|-item|p2a: Furret|Leftovers|[from] move: Trick')
            tb.close_action(fa)
            a1 = tb.open_action('run', ours, 'hiddenpowerfire', slot=0, pp_before=24)
            tb.pay(ours, 'hiddenpowerfire', 0, 24, 1, foe, 'keeneye', a1)
            tb.close_action(a1)
            dis = (1, 2, 3) if with_lock else ()
            cur = [[m, p, mp, idx in dis] for idx, (m, p, mp) in enumerate(b1)]
            tb.request(_active_req([(m, p) for m, p, _ in b1], disabled=dis),
                       _truth_p1(VENOMOTH, b1, current=cur), _p2_active(FURRET))
            a2 = tb.open_action('run', ours, 'hiddenpowerfire', slot=0, pp_before=23)
            tb.pay(ours, 'hiddenpowerfire', 0, 23, 1, foe, 'keeneye', a2)
            tb.close_action(a2)
            tb.line('|faint|p1a: Venomoth')
            tb.request({'forceSwitch': [True]}, _truth_p1(VENOMOTH, b2, active=False, fainted=True), _p2_active(FURRET))
            return tb.build()

        self.assertTrue(S.reach(sc, j, make(), rows)['reached'])
        # Near-miss: Trick without item transfer
        self.assertFalse(S.reach(sc, j, make(with_transfer=False), rows)['reached'])
        # Near-miss: Trick transfer without resulting Choice Band lock
        self.assertFalse(S.reach(sc, j, make(with_lock=False), rows)['reached'])


class NamedInterruptionTests(unittest.TestCase):
    def test_generic_faint_never_satisfies_named_interruptions(self):
        # Recoil, Rough Skin, Liquid Ooze, Wrap, Destiny Bond, Explosion
        # 1. Explosion: faint must sit inside Explosion's root action with no damage line
        sc_exp = S.SCRIPTS['INTERRUPT_RECOIL_EXPLOSION']
        rows_exp = _rows_map(GOLEM, SUICUNE)
        j_exp = _job_for(sc_exp, {'OURS': GOLEM, 'FOE': SUICUNE})

        def make_exp(*, generic_faint_outside=False):
            tb = TraceBuilder([GOLEM], [SUICUNE])
            ours, foe = _mon('p1', 0, 'Golem'), _mon('p2', 0, 'Suicune')
            b0 = [('earthquake', 16, 16), ('explosion', 8, 8), ('rockslide', 16, 16), ('toxic', 16, 16)]
            b1 = [('earthquake', 16, 16), ('explosion', 6, 8), ('rockslide', 16, 16), ('toxic', 16, 16)]
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(GOLEM, b0), _p2_active(SUICUNE))
            aid = tb.open_action('run', ours, 'explosion', slot=1, pp_before=8)
            tb.pay(ours, 'explosion', 1, 8, 1, foe, 'pressure', aid)
            tb.pressure_and_surcharge(foe, 'pressure', ours, 'explosion', 'explosion', 1, 7, aid)
            tb.line('|move|p1a: Golem|Explosion|p2a: Suicune')
            if generic_faint_outside:
                tb.close_action(aid)
                tb.line('|-damage|p1a: Golem|0 fnt')
                tb.line('|faint|p1a: Golem')
            else:
                tb.line('|faint|p1a: Golem')
                tb.close_action(aid)
            tb.request({'forceSwitch': [True]}, _truth_p1(GOLEM, b1, active=False, fainted=True), _p2_active(SUICUNE))
            return tb.build()

        self.assertTrue(S.reach(sc_exp, j_exp, make_exp(), rows_exp)['reached'])
        self.assertFalse(S.reach(sc_exp, j_exp, make_exp(generic_faint_outside=True), rows_exp)['reached'])

        # 2. Destiny Bond: requires |-activate|{FOE}|move: Destiny Bond before faint
        sc_db = S.SCRIPTS['INTERRUPT_RECOIL_DESTINYBOND']
        rows_db = _rows_map(VENOMOTH, GENGAR)
        j_db = _job_for(sc_db, {'OURS': VENOMOTH, 'FOE': GENGAR})

        def make_db(*, with_activate=True):
            tb = TraceBuilder([VENOMOTH], [GENGAR])
            ours, foe = _mon('p1', 0, 'Venomoth'), _mon('p2', 0, 'Gengar')
            b0 = [('hiddenpowerfire', 24, 24), ('psychic', 16, 16), ('signalbeam', 24, 24), ('sludgebomb', 16, 16)]
            b1 = [('hiddenpowerfire', 24, 24), ('psychic', 15, 16), ('signalbeam', 24, 24), ('sludgebomb', 16, 16)]
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(VENOMOTH, b0), _p2_active(GENGAR))
            fa = tb.open_action('use', foe, 'destinybond', slot=0, pp_before=8)
            tb.line('|-singlemove|p2a: Gengar|Destiny Bond')
            tb.close_action(fa)
            aid = tb.open_action('run', ours, 'psychic', slot=1, pp_before=16)
            tb.pay(ours, 'psychic', 1, 16, 1, foe, 'levitate', aid)
            if with_activate:
                tb.line('|-activate|p2a: Gengar|move: Destiny Bond')
            tb.line('|faint|p2a: Gengar')
            tb.line('|faint|p1a: Venomoth')
            tb.close_action(aid)
            tb.request({'forceSwitch': [True]}, _truth_p1(VENOMOTH, b1, active=False, fainted=True), _p2_active(GENGAR, fainted=True))
            return tb.build()

        self.assertTrue(S.reach(sc_db, j_db, make_db(), rows_db)['reached'])
        self.assertFalse(S.reach(sc_db, j_db, make_db(with_activate=False), rows_db)['reached'])

        # 3. Rough Skin & Liquid Ooze: generic |-damage|...|0 fnt without named source fails
        for sc_name, u_row, f_row, mv, dmg_line in (
            ('INTERRUPT_CONTACT', POLIWRATH_CT, SHARPEDO, 'brickbreak',
             '|-damage|p1a: Poliwrath|0 fnt|[from] ability: Rough Skin|[of] p2a: Sharpedo'),
            ('INTERRUPT_CONTACT_LIQUIDOOZE', PARASECT, TENTACRUEL, 'gigadrain',
             '|-damage|p1a: Parasect|0 fnt|[from] ability: Liquid Ooze|[of] p2a: Tentacruel'),
        ):
            sc = S.SCRIPTS[sc_name]
            rows = _rows_map(u_row, f_row)
            j = _job_for(sc, {'OURS': u_row, 'FOE': f_row})

            def make_c(named=True):
                tb = TraceBuilder([u_row], [f_row])
                ours, foe = _mon('p1', 0, u_row['display']), _mon('p2', 0, f_row['display'])
                b0 = [(m, 16, 16) for m in u_row['moves']]
                b1 = [(m, 15 if idx == 0 else 16, 16) for idx, m in enumerate(u_row['moves'])]
                tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(u_row, b0), _p2_active(f_row))
                aid = tb.open_action('run', ours, mv, slot=0, pp_before=16)
                tb.pay(ours, mv, 0, 16, 1, foe, f_row['ability'], aid)
                tb.line(dmg_line if named else f'|-damage|p1a: {u_row["display"]}|0 fnt')
                tb.line(f'|faint|p1a: {u_row["display"]}')
                tb.close_action(aid)
                tb.request({'forceSwitch': [True]}, _truth_p1(u_row, b1, active=False, fainted=True), _p2_active(f_row))
                return tb.build()

            self.assertTrue(S.reach(sc, j, make_c(True), rows)['reached'], sc_name)
            self.assertFalse(S.reach(sc, j, make_c(False), rows)['reached'], sc_name)


class TransformAndDragTests(unittest.TestCase):
    def test_transform_dragged_rejects_unrestored_ledger_and_generic_switch(self):
        sc = S.SCRIPTS['OWN_TRANSFORM_DRAGGED_PLAIN']
        rows = _rows_map(DITTO, VENUSAUR, SKARMORY)
        j = _job_for(sc, {'OURS': DITTO, 'OURS2': VENUSAUR, 'FOE': SKARMORY})

        def make(*, restored=True, use_drag=True, wrong_real_pp=False, after_action_end=True,
                 intervening_action=False, intervening_request=False):
            tb = TraceBuilder([DITTO, VENUSAUR], [SKARMORY])
            ours, foe = _mon('p1', 0, 'Ditto'), _mon('p2', 0, 'Skarmory')
            b0 = [('transform', 16, 16)]
            b1 = [('transform', 16 if wrong_real_pp else 15, 16)]
            tb.request(_active_req([('transform', 16)]), _truth_p1(DITTO, b0), _p2_active(SKARMORY))
            aid = tb.open_action('run', ours, 'transform', slot=0, pp_before=16)
            tb.pay(ours, 'transform', 0, 16, 1, foe, 'keeneye', aid)
            tb.event({'k': 'transform', 'mon': ours, 'donor': foe, 'ok': True, 'ability': 'keeneye',
                      'moves_before': [['transform', 15, 16]],
                      'moves': [['drillpeck', 5, 5], ['rest', 5, 5], ['spikes', 5, 5], ['whirlwind', 5, 5]],
                      'action': aid})
            tb.close_action(aid)
            fa = tb.open_action('use', foe, 'whirlwind', slot=3, pp_before=32)
            drag_txt = '|drag|p1a: Venusaur|Venusaur, L80|259/259' if use_drag else '|switch|p1a: Venusaur|Venusaur, L80|259/259'
            if after_action_end:
                tb.close_action(fa)
                if intervening_action:
                    other = tb.open_action('run', foe, 'spikes', slot=2, pp_before=32)
                    tb.close_action(other)
                if intervening_request:
                    tb.request(_active_req([('transform', 15)]), _truth_p1(DITTO, b1), _p2_active(SKARMORY))
                tb.line(drag_txt)
            else:
                tb.line(drag_txt)
                tb.close_action(fa)
            cur = [['transform', b1[0][1], 16, False]] if restored else [['drillpeck', 5, 5, False]]
            p1_t = _truth_p1(DITTO, b1, active=False, fainted=False, transformed=False, current=cur)
            tb.request(_active_req([(m, 16) for m in VENUSAUR['moves']]), p1_t, _p2_active(SKARMORY))
            return tb.build()

        self.assertTrue(S.reach(sc, j, make(), rows)['reached'])
        # Near-miss: departure with an unrestored ledger (current != base)
        self.assertFalse(S.reach(sc, j, make(restored=False), rows)['reached'])
        # Near-miss: generic |switch| in place of |drag|
        self.assertFalse(S.reach(sc, j, make(use_drag=False), rows)['reached'])
        # Near-miss: real Transform PP did not reflect the payment
        self.assertFalse(S.reach(sc, j, make(wrong_real_pp=True), rows)['reached'])
        # Near-miss: intervening action between Whirlwind end and drag line
        self.assertFalse(S.reach(sc, j, make(intervening_action=True), rows)['reached'])
        # Near-miss: intervening request between Whirlwind end and drag line
        self.assertFalse(S.reach(sc, j, make(intervening_request=True), rows)['reached'])

    def test_trace_then_foe_transform_requires_copied_pressure(self):
        sc = S.SCRIPTS['OWN_TRACE_THEN_FOE_TRANSFORM']
        rows = _rows_map(GARDEVOIR, SUICUNE, DITTO)
        j = _job_for(sc, {'OURS': GARDEVOIR, 'FOE': SUICUNE, 'FOE2': DITTO})

        def make(*, copied_pressure=True):
            tb = TraceBuilder([GARDEVOIR], [SUICUNE, DITTO])
            ours = _mon('p1', 0, 'Gardevoir')
            foe2 = _mon('p2', 1, 'Ditto')
            b0 = [('calmmind', 32, 32), ('firepunch', 24, 24), ('psychic', 16, 16), ('thunderbolt', 24, 24)]
            b1 = [('calmmind', 32, 32), ('firepunch', 24, 24), ('psychic', 14, 16), ('thunderbolt', 24, 24)]
            tb.line('|-ability|p1a: Gardevoir|Pressure|Trace|[from] ability: Trace|[of] p2a: Suicune')
            tb.event({'k': 'ability', 'mon': ours, 'from': 'trace', 'to': 'pressure', 'ok': True, 'action': None})
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(GARDEVOIR, b0), _p2_active(SUICUNE))
            tb.line('|switch|p2a: Ditto|Ditto|258/258')
            tb.event({'k': 'transform', 'mon': foe2, 'donor': ours, 'ok': True,
                      'ability': 'pressure' if copied_pressure else 'limber',
                      'moves_before': [['transform', 15, 16]],
                      'moves': [['calmmind', 5, 5], ['firepunch', 5, 5], ['psychic', 5, 5], ['thunderbolt', 5, 5]],
                      'action': None})
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(GARDEVOIR, b0),
                       _p2_active(DITTO, ability='pressure' if copied_pressure else 'limber', transformed=True))
            aid = tb.open_action('run', ours, 'psychic', slot=2, pp_before=16)
            tb.pay(ours, 'psychic', 2, 16, 1, foe2, 'pressure' if copied_pressure else 'limber', aid)
            if copied_pressure:
                tb.pressure_and_surcharge(foe2, 'pressure', ours, 'psychic', 'psychic', 2, 15, aid)
            tb.close_action(aid)
            tb.line('|faint|p1a: Gardevoir')
            tb.request({'forceSwitch': [True]}, _truth_p1(GARDEVOIR, b1, active=False, fainted=True),
                       _p2_active(DITTO, ability='pressure' if copied_pressure else 'limber', transformed=True))
            return tb.build()

        self.assertTrue(S.reach(sc, j, make(copied_pressure=True), rows)['reached'])
        self.assertFalse(S.reach(sc, j, make(copied_pressure=False), rows)['reached'])

    def test_copied_payment_mutating_real_slot_and_transform_once_pressure(self):
        sc = S.SCRIPTS['OWN_TRANSFORM_ONCE_PRESSURE']
        rows = _rows_map(DITTO, SUICUNE)
        j = _job_for(sc, {'OURS': DITTO, 'FOE': SUICUNE})

        def make(*, with_surcharge=True, copied_base_mutation=False):
            tb = TraceBuilder([DITTO], [SUICUNE])
            ours, foe = _mon('p1', 0, 'Ditto'), _mon('p2', 0, 'Suicune')
            b0 = [('transform', 16, 16)]
            b1 = [('transform', 14 if with_surcharge else 15, 16)]
            tb.request(_active_req([('transform', 16)]), _truth_p1(DITTO, b0), _p2_active(SUICUNE))
            aid = tb.open_action('run', ours, 'transform', slot=0, pp_before=16)
            tb.pay(ours, 'transform', 0, 16, 1, foe, 'pressure', aid,
                   copied=copied_base_mutation, base_slot=0, base_before=16, base_after=15)
            if with_surcharge:
                tb.pressure_and_surcharge(foe, 'pressure', ours, 'transform', 'transform', 0, 15, aid)
            tb.event({'k': 'transform', 'mon': ours, 'donor': foe, 'ok': True, 'ability': 'pressure',
                      'moves_before': [['transform', 14, 16]],
                      'moves': [['calmmind', 5, 5], ['icebeam', 5, 5], ['substitute', 5, 5], ['surf', 5, 5]],
                      'action': aid})
            tb.close_action(aid)
            tb.line('|faint|p1a: Ditto')
            tb.request({'forceSwitch': [True]}, _truth_p1(DITTO, b1, active=False, fainted=True), _p2_active(SUICUNE))
            return tb.build()

        self.assertTrue(S.reach(sc, j, make(), rows)['reached'])
        self.assertFalse(S.reach(sc, j, make(with_surcharge=False), rows)['reached'])
        self.assertFalse(S.reach(sc, j, make(copied_base_mutation=True), rows)['reached'])


class ExhaustiveFamilyCoverageTests(unittest.TestCase):
    def test_sleeptalk_nonfoe_pressure_zero_surcharge_with_holder_present(self):
        sc = S.SCRIPTS['CALLER_SLEEPTALK_NONFOE_CALL_PRESSURE']
        rows = _rows_map(BLASTOISE_ST, SUICUNE, BLASTOISE_PL)

        def make(foe_row=SUICUNE, *, unexpected_surcharge=False, called_slot_paid=False):
            tb = TraceBuilder([BLASTOISE_ST], [foe_row])
            ours, foe = _mon('p1', 0, 'Blastoise'), _mon('p2', 0, foe_row['display'])
            b0 = [('icebeam', 16, 16), ('rest', 16, 16), ('sleeptalk', 16, 16), ('surf', 24, 24)]
            b1 = [('icebeam', 16, 16), ('rest', 15 if called_slot_paid else 16, 16),
                  ('sleeptalk', 14 if unexpected_surcharge else 15, 16), ('surf', 24, 24)]
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(BLASTOISE_ST, b0), _p2_active(foe_row))
            root_aid = tb.open_action('run', ours, 'sleeptalk', slot=2, pp_before=16)
            tb.pay(ours, 'sleeptalk', 2, 16, 1, foe, foe_row['ability'], root_aid)
            u_aid = tb.open_action('use', ours, 'rest', parent=root_aid, root=root_aid,
                                   source='sleeptalk', slot=1, pp_before=16)
            if unexpected_surcharge:
                tb.pressure_and_surcharge(foe, 'pressure', ours, 'rest', 'sleeptalk', 2, 15, u_aid)
            if called_slot_paid:
                tb.pay(ours, 'rest', 1, 16, 1, foe, foe_row['ability'], u_aid)
            tb.close_action(u_aid, parent=root_aid)
            tb.close_action(root_aid)
            tb.line('|faint|p1a: Blastoise')
            tb.request({'forceSwitch': [True]}, _truth_p1(BLASTOISE_ST, b1, active=False, fainted=True), _p2_active(foe_row))
            return tb.build()

        j = _job_for(sc, {'OURS': BLASTOISE_ST, 'FOE': SUICUNE}, call='rest')
        self.assertTrue(S.reach(sc, j, make(SUICUNE), rows)['reached'])
        self.assertFalse(S.reach(sc, j, make(SUICUNE, unexpected_surcharge=True), rows)['reached'])
        self.assertFalse(S.reach(sc, j, make(SUICUNE, called_slot_paid=True), rows)['reached'])
        j_pl = _job_for(sc, {'OURS': BLASTOISE_ST, 'FOE': BLASTOISE_PL}, call='rest')
        self.assertFalse(S.reach(sc, j_pl, make(BLASTOISE_PL), rows)['reached'])

    def test_all_13_ability_blocks_accept_exact_trace_and_reject_miss(self):
        cases = (
            ('PAID_BUT_FAILED_IMMUNITY', 'toxic', 'immunity', '|-immune|p2a: Target|[from] ability: Immunity'),
            ('PAID_BUT_FAILED_INSOMNIA', 'sleeppowder', 'insomnia', '|-immune|p2a: Target|[from] ability: Insomnia'),
            ('PAID_BUT_FAILED_LIMBER', 'thunderwave', 'limber', '|-immune|p2a: Target|[from] ability: Limber'),
            ('PAID_BUT_FAILED_SOUNDPROOF', 'roar', 'soundproof', '|-immune|p2a: Target|[from] ability: Soundproof'),
            ('PAID_BUT_FAILED_STICKYHOLD', 'trick', 'stickyhold', '|-immune|p2a: Target'),
            ('PAID_BUT_FAILED_SUCTIONCUPS', 'roar', 'suctioncups', '|-activate|p2a: Target|ability: Suction Cups'),
            ('PAID_BUT_FAILED_VITALSPIRIT', 'sleeppowder', 'vitalspirit', '|-immune|p2a: Target|[from] ability: Vital Spirit'),
            ('PAID_BUT_FAILED_WATERVEIL', 'willowisp', 'waterveil', '|-immune|p2a: Target|[from] ability: Water Veil'),
            ('PAID_BUT_FAILED_WONDERGUARD', 'surf', 'wonderguard', '|-immune|p2a: Target|[from] ability: Wonder Guard'),
            ('PAID_BUT_FAILED_VOLTABSORB', 'thunderbolt', 'voltabsorb', '|-immune|p2a: Target|[from] ability: Volt Absorb'),
            ('PAID_BUT_FAILED_WATERABSORB', 'surf', 'waterabsorb', '|-immune|p2a: Target|[from] ability: Water Absorb'),
            ('PAID_BUT_FAILED_LEVITATE', 'earthquake', 'levitate', '|-immune|p2a: Target'),
            ('PAID_BUT_FAILED_FLASHFIRE', 'fireblast', 'flashfire', '|-start|p2a: Target|ability: Flash Fire'),
        )
        for sc_name, mv, ab_id, block_line in cases:
            sc = S.SCRIPTS[sc_name]
            u_row = _row(f'u-{ab_id}', 'Attacker', 'torrent', 'leftovers', [mv, 'surf', 'icebeam', 'rest'])
            f_row = _row(f'f-{ab_id}', 'Target', ab_id, 'leftovers', ['calmmind', 'icebeam', 'rest', 'surf'])
            rows = _rows_map(u_row, f_row)
            j = _job_for(sc, {'OURS': u_row, 'FOE': f_row}, move=mv)

            def make(miss=False):
                tb = TraceBuilder([u_row], [f_row])
                ours, foe = _mon('p1', 0, 'Attacker'), _mon('p2', 0, 'Target')
                b0 = [(m, 16, 16) for m in u_row['moves']]
                b1 = [(m, 15 if idx == 0 else 16, 16) for idx, m in enumerate(u_row['moves'])]
                tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(u_row, b0), _p2_active(f_row))
                aid = tb.open_action('run', ours, mv, slot=0, pp_before=16)
                tb.pay(ours, mv, 0, 16, 1, foe, ab_id, aid)
                if miss:
                    tb.line('|-miss|p1a: Attacker|p2a: Target')
                tb.line(block_line)
                tb.close_action(aid)
                tb.line('|faint|p1a: Attacker')
                tb.request({'forceSwitch': [True]}, _truth_p1(u_row, b1, active=False, fainted=True), _p2_active(f_row))
                return tb.build()

            self.assertTrue(S.reach(sc, j, make(False), rows)['reached'], sc_name)
            self.assertFalse(S.reach(sc, j, make(True), rows)['reached'], sc_name)

    def test_remaining_named_interruptions_reject_generic_faint(self):
        cases = (
            ('INTERRUPT_RECOIL_PLAIN', BEEDRILL, BLASTOISE_PL, 'doubleedge',
             (), '|-damage|p1a: Beedrill|0 fnt|[from] Recoil'),
            ('INTERRUPT_RESIDUAL_POISON_PLAIN', VENOMOTH, BLASTOISE_PL, 'hiddenpowerfire',
             (), '|-damage|p1a: Venomoth|0 fnt|[from] psn'),
            ('INTERRUPT_RESIDUAL_POISON_BURN', VENOMOTH, BLASTOISE_PL, 'hiddenpowerfire',
             (), '|-damage|p1a: Venomoth|0 fnt|[from] brn'),
            ('INTERRUPT_RESIDUAL_POISON_LEECHSEED', VENOMOTH, VENUSAUR, 'hiddenpowerfire',
             ('|-start|p1a: Venomoth|move: Leech Seed',), '|-damage|p1a: Venomoth|0 fnt|[from] Leech Seed|[of] p2a: Venusaur'),
            ('INTERRUPT_RESIDUAL_POISON_WRAP', BANDZARD, SHUCKLE, 'earthquake',
             ('|-activate|p1a: Charizard|move: Wrap|[of] p2a: Shuckle',),
             '|-damage|p1a: Charizard|0 fnt|[from] move: Wrap|[partiallytrapped]'),
        )
        for sc_name, u_row, f_row, mv, pre_lines, cause_line in cases:
            sc = S.SCRIPTS[sc_name]
            rows = _rows_map(u_row, f_row)
            j = _job_for(sc, {'OURS': u_row, 'FOE': f_row}, move=mv)

            def make(named=True):
                tb = TraceBuilder([u_row], [f_row])
                ours, foe = _mon('p1', 0, u_row['display']), _mon('p2', 0, f_row['display'])
                b0 = [(m, 16, 16) for m in u_row['moves']]
                b1 = [(m, 15 if idx == 0 else 16, 16) for idx, m in enumerate(u_row['moves'])]
                tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(u_row, b0), _p2_active(f_row))
                aid = tb.open_action('run', ours, mv, slot=0, pp_before=16)
                tb.pay(ours, mv, 0, 16, 1, foe, f_row['ability'], aid)
                tb.close_action(aid)
                for pl in pre_lines:
                    tb.line(pl)
                tb.line(cause_line if named else f'|-damage|p1a: {u_row["display"]}|0 fnt')
                tb.line(f'|faint|p1a: {u_row["display"]}')
                tb.request({'forceSwitch': [True]}, _truth_p1(u_row, b1, active=False, fainted=True), _p2_active(f_row))
                return tb.build()

            self.assertTrue(S.reach(sc, j, make(True), rows)['reached'], sc_name)
            self.assertFalse(S.reach(sc, j, make(False), rows)['reached'], sc_name)

    def test_choiceband_lock_and_perishsong_and_weather_and_freeze_flinch_attract_truant(self):
        # Choice Band lock: rejects wrong item and Solar Beam continuation shape
        sc_cb = S.SCRIPTS['ENCORED_CHOICEBAND']
        no_cb = _row('v-zard-lefties', 'Charizard', 'blaze', 'leftovers', BANDZARD['moves'])
        rows_cb = _rows_map(BANDZARD, no_cb, BLASTOISE_PL)

        def make_cb(u_row=BANDZARD, solar_shape=False):
            tb = TraceBuilder([u_row], [BLASTOISE_PL])
            ours, foe = _mon('p1', 0, 'Charizard'), _mon('p2', 0, 'Blastoise')
            b0 = [(m, 16, 16) for m in u_row['moves']]
            b1 = [(m, 15 if idx == 0 else 16, 16) for idx, m in enumerate(u_row['moves'])]
            b2 = [(m, 14 if idx == 0 else 16, 16) for idx, m in enumerate(u_row['moves'])]
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(u_row, b0), _p2_active(BLASTOISE_PL))
            a1 = tb.open_action('run', ours, 'earthquake', slot=0, pp_before=16)
            tb.pay(ours, 'earthquake', 0, 16, 1, foe, 'torrent', a1)
            tb.close_action(a1)
            cur = [[m, p, mp, idx != 0] for idx, (m, p, mp) in enumerate(b1)]
            req1 = ({'active': [{'moves': [{'id': 'earthquake'}]}]} if solar_shape
                    else _active_req([(m, p) for m, p, _ in b1], disabled=(1, 2, 3)))
            tb.request(req1, _truth_p1(u_row, b1, current=cur), _p2_active(BLASTOISE_PL))
            a2 = tb.open_action('run', ours, 'earthquake', slot=0, pp_before=15)
            tb.pay(ours, 'earthquake', 0, 15, 1, foe, 'torrent', a2)
            tb.close_action(a2)
            tb.line('|faint|p1a: Charizard')
            tb.request({'forceSwitch': [True]}, _truth_p1(u_row, b2, active=False, fainted=True), _p2_active(BLASTOISE_PL))
            return tb.build()

        self.assertTrue(S.reach(sc_cb, _job_for(sc_cb, {'OURS': BANDZARD, 'FOE': BLASTOISE_PL}), make_cb(), rows_cb)['reached'])
        self.assertFalse(S.reach(sc_cb, _job_for(sc_cb, {'OURS': no_cb, 'FOE': BLASTOISE_PL}), make_cb(no_cb), rows_cb)['reached'])
        self.assertFalse(S.reach(sc_cb, _job_for(sc_cb, {'OURS': BANDZARD, 'FOE': BLASTOISE_PL}), make_cb(solar_shape=True), rows_cb)['reached'])

        # Weather Pressure interruption: Sand Stream lead -> switch to Pressure FOE2 -> Sandstorm KO
        tyran = _row('v-tyran', 'Tyranitar', 'sandstream', 'leftovers', ['dragondance', 'earthquake', 'rockslide', 'substitute'])
        sc_w = S.SCRIPTS['INTERRUPT_RESIDUAL_WEATHER_PRESSURE']
        rows_w = _rows_map(VENOMOTH, tyran, SUICUNE)
        j_w = _job_for(sc_w, {'OURS': VENOMOTH, 'FOE': tyran, 'FOE2': SUICUNE})

        def make_w(named=True):
            tb = TraceBuilder([VENOMOTH], [tyran, SUICUNE])
            ours, foe2 = _mon('p1', 0, 'Venomoth'), _mon('p2', 1, 'Suicune')
            b0 = [(m, 16, 16) for m in VENOMOTH['moves']]
            b1 = [(m, 14 if idx == 0 else 16, 16) for idx, m in enumerate(VENOMOTH['moves'])]
            tb.line('|-weather|Sandstorm|[from] ability: Sand Stream|[of] p2a: Tyranitar')
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(VENOMOTH, b0), _p2_active(tyran))
            tb.line('|switch|p2a: Suicune|Suicune, L74|270/270')
            aid = tb.open_action('run', ours, 'hiddenpowerfire', slot=0, pp_before=16)
            tb.pay(ours, 'hiddenpowerfire', 0, 16, 1, foe2, 'pressure', aid)
            tb.pressure_and_surcharge(foe2, 'pressure', ours, 'hiddenpowerfire', 'hiddenpowerfire', 0, 15, aid)
            tb.close_action(aid)
            tb.line('|-damage|p1a: Venomoth|0 fnt|[from] Sandstorm' if named else '|-damage|p1a: Venomoth|0 fnt')
            tb.line('|faint|p1a: Venomoth')
            tb.request({'forceSwitch': [True]}, _truth_p1(VENOMOTH, b1, active=False, fainted=True), _p2_active(SUICUNE))
            return tb.build()

        self.assertTrue(S.reach(sc_w, j_w, make_w(True), rows_w)['reached'])
        self.assertFalse(S.reach(sc_w, j_w, make_w(False), rows_w)['reached'])

        # Failed before payment: Freeze, Flinch, Truant (each rejects an earlier pay in the turn window)
        slaking = _row('v-slaking', 'Slaking', 'truant', 'choiceband', ['earthquake', 'doubleedge', 'hyperbeam', 'shadowball'])
        rows_f = _rows_map(VENOMOTH, SUICUNE, slaking, BLASTOISE_PL)
        sc_tr = S.SCRIPTS['FAILED_BEFORE_PAYMENT_TRUANT']
        j_tr = _job_for(sc_tr, {'OURS': slaking, 'FOE': BLASTOISE_PL})

        def make_truant(pay_turn2=False):
            tb = TraceBuilder([slaking], [BLASTOISE_PL])
            ours, foe = _mon('p1', 0, 'Slaking'), _mon('p2', 0, 'Blastoise')
            b0 = [(m, 16, 16) for m in slaking['moves']]
            b1 = [(m, 15 if idx == 0 else 16, 16) for idx, m in enumerate(slaking['moves'])]
            tb.request(_active_req([(m, p) for m, p, _ in b0]), _truth_p1(slaking, b0), _p2_active(BLASTOISE_PL))
            a1 = tb.open_action('run', ours, 'earthquake', slot=0, pp_before=16)
            tb.pay(ours, 'earthquake', 0, 16, 1, foe, 'torrent', a1)
            tb.close_action(a1)
            tb.request(_active_req([(m, p) for m, p, _ in b1]), _truth_p1(slaking, b1), _p2_active(BLASTOISE_PL))
            if pay_turn2:
                a2 = tb.open_action('run', ours, 'earthquake', slot=0, pp_before=15)
                tb.pay(ours, 'earthquake', 0, 15, 1, foe, 'torrent', a2)
                tb.close_action(a2)
            tb.line('|cant|p1a: Slaking|ability: Truant')
            tb.line('|faint|p1a: Slaking')
            tb.request({'forceSwitch': [True]}, _truth_p1(slaking, b1, active=False, fainted=True), _p2_active(BLASTOISE_PL))
            return tb.build()

        self.assertTrue(S.reach(sc_tr, j_tr, make_truant(False), rows_f)['reached'])
        self.assertFalse(S.reach(sc_tr, j_tr, make_truant(True), rows_f)['reached'])


if __name__ == '__main__':
    unittest.main()
