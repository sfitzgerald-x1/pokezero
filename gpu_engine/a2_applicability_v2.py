"""A2 applicability, amendment v1 (2026-12-15): the registered rule text is A2-APPLICABILITY-AMENDMENT-v1.md.

It amends `a2_applicability` (registered 0364a3f8, kept unchanged for the record); everything not restated here is
that module's rule (history model, classifications copied_slot, undetermined_possession, wake_known_candidate_set and
reader_keeps_no_mark, opponent-only item anchors, no own S-PP.raw, pseudo-moves skipped by rule).

A. Inputs: the bound simulator boundary stream, the frozen capability manifest, the route's reader set, and the
   boundary kind per observer seat, derived from the simulator and the bound driver only. A reader's absence or
   refusal is never an input: it fails the cell. "Not applicable" is never derived from observed absence.
B. Boundary kinds per observer seat: PR (played, requested: a request that is not `wait`), PW (played, waiting: a
   `wait` request or none while the other seat decides), NT (natural terminal: battle.ended), NS (nonterminal stop:
   turn cap or script end), PD (at or after the first mismatch by the closed status/phase table).
C. Model fields (emitted columns) apply only at PR: S-PP.effective fraction/valid, S-PP.own_fraction, S-ITEM.possession
   held_col, S-SLEEP.normalized, S-STATUS.token; at PW/NT/NS they are classified `omitted` no_view_<kind>. Carry fields
   (retained state) apply at PR, PW and NT: S-PP.effective used (opponent), S-PP.raw, S-ITEM.possession present,
   .removed, .knocked (by capability), .revealed, S-SLEEP.raw, S-STATUS.carry. Reader set: PR and PW, the route's
   readers that the capability manifest supports for the field; NT, {D, W} of those (no P). NS and PD enumerate
   nothing scored. Mixed anchors are split at field level: every cell names its fields exactly.
D. S-STATUS.token (model, PR): the emitted secondary categorical status; expected simulator truth, a fainted own member
   cleared, a fainted opponent its pre-faint status; OOV, absent or a non-status label fails. S-STATUS.carry (carry;
   PR, PW, NT): each reader's retained status, from the simulator history (opponent: last publicly shown, retained
   through the faint; own: the registered own-role clearing rule); per-reader support is the capability manifest's
   `status_carry` key, required (a manifest without it refuses).
E. Own-role carry cells exist only where the capability manifest says the reader retains that own quantity; an expected
   carry the reader dropped fails.
F. At NT: opponent PP and possession contribute carry fields only; their model fields, own S-PP.effective,
   S-SLEEP.normalized and S-STATUS.token are omitted no_view_NT; S-STATUS.carry applies to {D, W}.
"""
from . import a2_applicability as base

KINDS = ('PR', 'PW', 'NT', 'NS', 'PD')
MODEL_FIELDS = {
    ('S-PP.effective', 'opponent'): ('fraction', 'valid'),
    ('S-PP.effective', 'own'): ('fraction', 'valid'),
    ('S-PP.own_fraction', 'own'): ('fraction',),
    ('S-ITEM.possession', 'opponent'): ('held_col',),
    ('S-SLEEP.normalized', 'own'): ('value',),
    ('S-SLEEP.normalized', 'opponent'): ('value',),
    ('S-STATUS.token', 'own'): ('label',),
    ('S-STATUS.token', 'opponent'): ('label',),
}
CARRY_FIELDS = {
    ('S-PP.effective', 'opponent'): ('used',),
    ('S-PP.raw', 'opponent'): ('used',),
    ('S-ITEM.possession', 'opponent'): ('present',),
    ('S-ITEM.removed', 'opponent'): ('removed',),
    ('S-ITEM.knocked', 'opponent'): ('knocked',),
    ('S-ITEM.revealed', 'opponent'): ('revealed',),
    ('S-SLEEP.raw', 'own'): ('counters',),
    ('S-SLEEP.raw', 'opponent'): ('counters',),
}


def status_carry_readers(capabilities, readers):
    """The readers whose capability manifest says they retain a status carry (`status_carry`, required)."""
    out = []
    for r in readers:
        entry = (capabilities.get('readers') or {}).get(r)
        if entry is None or 'status_carry' not in entry:
            raise ValueError(f'capability manifest: reader {r!r} has no status_carry entry (required by amendment D)')
        if entry['status_carry']:
            out.append(r)
    return tuple(out)


def cells(history, b, capabilities, own_pp_readers, kinds, route_readers):
    """Every cell of boundary b under the amendment: dicts with observer, side, physical, role, anchor, key, fields,
    classification and readers. `kinds` = (kind of seat 0, kind of seat 1) per section B."""
    if len(kinds) != 2 or any(k not in KINDS for k in kinds):
        raise ValueError(f'boundary kinds required per seat, got {kinds!r}')
    route_readers = tuple(route_readers)
    out = []
    for c in base.cells(history, b, capabilities, own_pp_readers, readers=route_readers):
        kind = kinds[c['observer']]
        if kind in ('NS', 'PD'):
            continue
        model = MODEL_FIELDS.get((c['anchor'], c['role']), ())
        carry = CARRY_FIELDS.get((c['anchor'], c['role']), ())
        cls = c['classification']
        if cls == 'terminal':
            cls = base.ANCHORED
        readers = tuple(c['readers'])
        if model:
            if kind == 'PR':
                out.append(dict(c, fields=model, classification=cls, readers=readers))
            else:
                out.append(dict(c, fields=model, classification=f'no_view_{kind}', readers=readers))
        if carry:
            carry_readers = tuple(r for r in readers if kind != 'NT' or r in ('D', 'W'))
            if carry_readers:
                out.append(dict(c, fields=carry, classification=cls, readers=carry_readers))
    for observer in (0, 1):
        kind = kinds[observer]
        if kind in ('NS', 'PD'):
            continue
        readers = status_carry_readers(capabilities, route_readers)
        if kind == 'NT':
            readers = tuple(r for r in readers if r in ('D', 'W'))
        if not readers:
            continue
        for side in (0, 1):
            role = 'own' if side == observer else 'opponent'
            for m in history.mons[side]:
                if role == 'opponent' and (side, m.physical) not in history.seen:
                    continue
                out.append(dict(observer=observer, side=side, physical=m.physical, role=role, anchor='S-STATUS.carry',
                                key='status', fields=('status',), classification=base.ANCHORED, readers=readers))
    return out
