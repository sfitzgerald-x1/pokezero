"""Prospective routing and auditable complete ordinary-carry cell emissions.

Routing inspects only a source-bound root. An admitted path never falls back
because of a cap, output or comparison result. Terminal audit reconstructs the
same input partition, then lifts both independently retained outputs per cell.
"""
from dataclasses import asdict, dataclass, fields
from fractions import Fraction
import hashlib
import json
import math

from . import carry_law as algebra, future_state as mapping, ordinary_law as ordinary
from .finite_law import COORDINATES,CardinalityRefusal,ResidueDomain

SCHEMA = 'pokezero.complete-ordinary-carry-panel.v1'
EVIDENCE = 'pokezero.complete-ordinary-cell-emissions.v1'
CRITERION = 'exact-rational-full-output-law'


def contract(entry):
    if 'ordinary_carry' not in entry:return None
    cfg=entry['ordinary_carry']
    if (type(cfg) is not dict or set(cfg)!={'schema','criterion','max_output_nodes'}
            or cfg['schema']!=SCHEMA or cfg['criterion']!=CRITERION
            or type(cfg['max_output_nodes']) is not int or cfg['max_output_nodes']<=0
            or entry.get('constructor_provenance') is None):
        raise ValueError('EXPLICIT_COMPLETE_ORDINARY_PROTOCOL_AND_ORIGINALS_REQUIRED')
    return cfg


def dispatch(route):
    return dict(schema=SCHEMA,route=route,criterion=CRITERION if route=='ordinary_carry'
        else 'legacy-per-key-tolerance' if route in ('legacy','conditional') else 'whole-slot-unit-unknown')


@dataclass(frozen=True)
class Dispatch:
    admission: dict
    plan: object


def ordinary_plan(state,actions,table,metadata,native,entry):
    try:return ordinary.plan_for_state(state,actions,table,metadata,cap=entry['max_cases'],native_input=native)
    except CardinalityRefusal as error:
        return mapping.Refused((mapping.Gap('ordinary_plan','CHANCE_CARDINALITY_CAP',str(error)),),
            mapping._freeze(mapping._sample(state,0)))


def consumer_certificate(plan):
    return dict(kind='ordinary_carry',source=plan.source_certificate,table=plan.table_certificate,
        axes=[asdict(axis) for axis in plan.law.axes],cardinality=plan.law.cardinality,
        native_input=plan.native_input.raw_native,native_actions=asdict(plan.native_actions),address=plan.address)


def route_current(state,actions,table,metadata,native,entry):
    """Pure native admission precedes planning/caps and all engine cases."""
    domain=ordinary.root_domain(native,actions)
    if not domain['supported']:
        from .chance_consumers import plan_for_state
        plan=plan_for_state(state,0,actions,table,metadata,cap=entry['max_cases'],native_input=native)
        return Dispatch(dict(dispatch('legacy'),native_domain_refusal=domain['reason']),plan)
    plan=ordinary_plan(state,actions,table,metadata,native,entry)
    return Dispatch(dispatch('ordinary_carry'),plan)


def _canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def _axes(plan):
    rows=[]
    for axis in plan.axes:
        row=asdict(axis)
        row['observations']=[dict(kind=o.kind,argument={'fraction':[o.argument.numerator,o.argument.denominator]}
            if type(o.argument) is Fraction else o.argument) for o in axis.observations]
        rows.append(row)
    return json.loads(_canonical(rows))


def cell_binding(cell):
    # Gen 3 batch W26: a finite_law.ResidueDomain (conversion_type) binds by its exact definition; a listed domain's bytes
    # are unchanged.
    domains=[(name,dict(bound=members.bound,modulus=members.modulus,residues=members.residues)
        if type(members) is ResidueDomain else members) for name,members in cell.domains]
    return hashlib.sha256(_canonical([cell.partition_identity,cell.case.values,
        str(cell.case.mass),domains]).encode()).hexdigest()


def encode_output(output):
    expressions=[]
    for name,value in output.expressions:
        if isinstance(value,algebra.Copy):row=dict(name=name,copy=value.coordinate)
        elif isinstance(value,algebra.Constant):row=dict(name=name,constant=value.value)
        else:raise ValueError('UNCLASSIFIED_OUTPUT_EXPRESSION')
        expressions.append(row)
    return dict(physical=output.physical,capsule=dict(version=1,schema='pokezero.suspended-turn',
        **dict(output.capsule)),expressions=expressions)


def emission(index,cell,jax,native):
    return dict(index=index,cell_sha256=cell_binding(cell),mass=str(cell.case.mass),
        jax=encode_output(jax),native=encode_output(native))


def evidence(plan,rows):
    return dict(schema=EVIDENCE,criterion=CRITERION,axes=_axes(plan),
        space=ordinary.SPACE.bounds,emissions=rows)


def _finite(value):
    if isinstance(value,(list,tuple)):
        for item in value:_finite(item)
    elif type(value) is dict:
        for item in value.values():_finite(item)
    elif type(value) is float and not math.isfinite(value):
        raise ValueError('NONFINITE_PHYSICAL_OUTPUT')


def _physical_schema(plan):
    parent=mapping.canonical_native_future(plan.native_input.state,plan.native_input.certificate,
        installations=mapping.no_installation())
    if isinstance(parent,mapping.Refused):raise ValueError('INVALID_BOUND_PHYSICAL_SCHEMA')
    return tuple((name,type(value)) for name,value in parent.key)


def _decode_output(row,physical_schema,address):
    if type(row) is not dict or set(row)!={'physical','capsule','expressions'}:
        raise ValueError('COMPLETE_OUTPUT_EVIDENCE_REQUIRED')
    if type(row['physical']) is not list or type(row['expressions']) is not list:
        raise ValueError('OUTPUT_EVIDENCE_TYPES')
    _finite(row['physical']);physical=mapping._freeze(row['physical']);hash(physical)
    if (len(physical)!=len(physical_schema)
            or any(type(pair) is not tuple or len(pair)!=2 or type(pair[0]) is not str
                for pair in physical)
            or tuple((pair[0],type(pair[1])) for pair in physical)!=physical_schema):
        raise ValueError('COMPLETE_UNIQUE_TYPED_PHYSICAL_LAYOUT_REQUIRED')
    capsule=ordinary._capsule(row['capsule']);expressions=[]
    for value in row['expressions']:
        if type(value) is not dict or set(value) not in ({'name','copy'},{'name','constant'}):
            raise ValueError('OUTPUT_EXPRESSION_EVIDENCE_SCHEMA')
        if type(value['name']) is not str:raise ValueError('OUTPUT_EXPRESSION_NAME')
        if 'copy' in value:
            if type(value['copy']) is not str or value['copy'] not in dict(COORDINATES):raise ValueError('OUTPUT_COPY_COORDINATE')
            expression=algebra.Copy(value['copy'])
        else:
            if type(value['constant']) is not int:raise ValueError('OUTPUT_CONSTANT_INTEGER')
            expression=algebra.Constant(value['constant'])
        expressions.append((value['name'],expression))
    output=ordinary.Output(physical,capsule,tuple(expressions))
    ordinary.validate_output_address(output,address)
    return output


def audit_evidence(payload,plan,entry):
    """No case execution: rebuild exact cells and both full output pushforwards."""
    cfg=contract(entry)
    if cfg is None:raise ValueError('UNREGISTERED_ORDINARY_OUTPUT_METHOD')
    if (type(payload) is not dict or set(payload)!={'schema','criterion','axes','space','emissions'}
            or payload['schema']!=EVIDENCE or payload['criterion']!=CRITERION
            or _canonical(payload['axes'])!=_canonical(_axes(plan.law))
            or _canonical(payload['space'])!=_canonical(ordinary.SPACE.bounds)
            or type(payload['emissions']) is not list):
        raise ValueError('BOUND_OUTPUT_PARTITION_SPACE_AND_CRITERION_REQUIRED')
    cells=tuple(algebra.execution_cells(plan.law,cap=entry['max_cases']))
    if len(payload['emissions'])!=len(cells):raise ValueError('INCOMPLETE_CELL_EMISSIONS')
    reference=[];native=[];physical_schema=_physical_schema(plan)
    for index,(row,cell) in enumerate(zip(payload['emissions'],cells,strict=True)):
        if (type(row) is not dict or set(row)!={'index','cell_sha256','mass','jax','native'}
                or type(row['index']) is not int or row['index']!=index
                or row['cell_sha256']!=cell_binding(cell) or type(row['mass']) is not str
                or row['mass']!=str(cell.case.mass)):
            raise ValueError('CELL_COVERAGE_OR_MASS_CHANGED')
        reference.append(_decode_output(row['jax'],physical_schema,plan.address).term(plan.law,cell))
        native.append(_decode_output(row['native'],physical_schema,plan.address).term(plan.law,cell))
    return algebra.compare(algebra.OutputLaw(ordinary.SPACE,tuple(reference)),
        algebra.OutputLaw(ordinary.SPACE,tuple(native)),mass_tolerance=Fraction(),
        max_nodes=cfg['max_output_nodes'])


def _batched(raw, *, i2_table=None, installations=None):
    import numpy as np
    from .state import BattleState
    # Gen 3 batch W17's three leaves (finite_gameplay_comparison.W17_FIELDS) come all together or not at all, and only on a
    # layout that carries W11's Lock-On leaves. A root that carries them keeps its own party order, validated here
    # (INVALID_PARTY_ORDER). A root from before W17 records no order: it decodes only with both sides' complete
    # installation histories (`installations`), else it refuses PARTY_ORDER_HISTORY_UNAVAILABLE; its Fury Cutter leaves are
    # zero (no earlier engine admitted the move).
    from .finite_gameplay_comparison import (ATTACK_RECORD_FIELDS, BOUNCE_ACCURACY_FIELDS, CALLER_STREAM_BOUNDS,
                                             COPY_FIELDS, CRIT_THIRD_FIELDS, CRIT_THIRD_SHAPE,
                                             FURY_CUTTER_FIELDS, HELD_EXTRA_FIELDS, LAST_ITEM_FIELDS, LOCK_ON_FIELDS,
                                             W17_FIELDS, crit_third_bank, held_extra_leaf, historical_last_item,
                                             historical_party_order, integral_cells, no_callers, no_copy_leaves,
                                             no_crit_third, no_fury_cutter, no_held_extra, party_order_rows)
    # Gen 3 batch W25: the attackedBy record and the two saved caller copies (ATTACK_RECORD_FIELDS, [2,6] each, and
    # CALLER_STREAM_BOUNDS, [2] each) exist only in the current layout, all six or none. A root carrying them must also
    # carry W27's saved bounce_accuracy copy (otherwise it is an older layout with leaves it never had: refused). A root
    # without them gains the empty record (moves 0, sources -1) and zero copies (no_callers).
    caller_fields = (*ATTACK_RECORD_FIELDS, *CALLER_STREAM_BOUNDS)
    caller_present = {name: raw[name] for name in caller_fields if name in raw}
    if caller_present:
        if len(caller_present) != len(caller_fields):
            raise ValueError('partial caller layout: refused')
        raw = {name: value for name, value in raw.items() if name not in caller_present}
        if not all(name in raw for name in BOUNCE_ACCURACY_FIELDS):
            raise ValueError('caller leaves on a layout from before W27: refused')
        for name in caller_fields:
            limit = CALLER_STREAM_BOUNDS.get(name)
            if (np.shape(caller_present[name]) != ((2, 6) if limit is None else (2,))
                    or not integral_cells(caller_present[name])
                    or limit is not None and not all(0 <= cell < limit for cell in caller_present[name])):
                raise ValueError('actual state shape/type changed: ' + name)
    # Gen 3 batch W27: W27's saved bounce_accuracy copy (BOUNCE_ACCURACY_FIELDS, [2] per root) exists from W27 on:
    # a root carrying it must also carry W26's copy/conversion leaves (otherwise it is an older layout with a leaf
    # it never had: refused). A root without it is the complete W26 layout or older, and gains it as zero (no earlier
    # engine dispatched Magic Coat, the copy's only reader).
    bounce_present = {name: raw[name] for name in BOUNCE_ACCURACY_FIELDS if name in raw}
    raw = {name: value for name, value in raw.items() if name not in bounce_present}
    if bounce_present and not all(name in raw for name in COPY_FIELDS):
        raise ValueError('bounce_accuracy copy on a layout from before W26: refused')
    # Gen 3 batch W26 (M13): the five copy/conversion leaves (COPY_FIELDS) come all together or not at all, and only on a
    # root carrying W24's last_item (otherwise: an older layout with leaves it never had, refused). A root without them
    # gains no_copy_leaves().
    copy_present = {name: raw[name] for name in COPY_FIELDS if name in raw}
    if copy_present and len(copy_present) != len(COPY_FIELDS):
        raise ValueError('partial copy/conversion layout: refused')
    raw = {name: value for name, value in raw.items() if name not in copy_present}
    if copy_present and not all(name in raw for name in LAST_ITEM_FIELDS):
        raise ValueError('copy/conversion leaves on a layout from before W24: refused')
    # Gen 3 batch W24: the persistent per-position last_item (LAST_ITEM_FIELDS, [2] per root) exists only from W24 on:
    # layout: a root carrying it must also carry W18's crit_third_draws (otherwise it is an older layout with a leaf it
    # never had: refused). A root without it is the complete W18 layout or older and gains it as zero ONLY where
    # provenance establishes zero eat / use history (historical_last_item: fresh initialisation, or i2_table.consumed
    # all False), else HISTORICAL_LAST_ITEM_UNAVAILABLE.
    last_item = {name: raw[name] for name in LAST_ITEM_FIELDS if name in raw}
    raw = {name: value for name, value in raw.items() if name not in last_item}
    if last_item and not all(name in raw for name in CRIT_THIRD_FIELDS):
        raise ValueError('W24 last_item on a layout from before W18: refused')
    # Gen 3 batch W18 (G8): W18's saved crit_third copy (CRIT_THIRD_FIELDS, [2,6] per root) exists only from W18 on:
    # a root carrying it must also carry W21's held-item leaves (otherwise it is an older layout with a leaf it
    # never had: refused), and the copy is validated on its own (crit_third_bank). A root without it is the complete W21
    # layout or older, and gains it as zero (no_crit_third: exact, since no pre-W18 admitted pool reached ratio 4; a
    # FOCUS_ENERGY bit on such a root refuses).
    crit = {name: raw[name] for name in CRIT_THIRD_FIELDS if name in raw}
    raw = {name: value for name, value in raw.items() if name not in crit}
    if crit and not all(name in raw for name in HELD_EXTRA_FIELDS):
        raise ValueError('crit_third copy on a layout from before W21: refused')
    if not crit and 'volatile' in raw:
        no_crit_third({'volatile': np.asarray([raw['volatile']])})   # refuses a historical FOCUS_ENERGY bit
    held = {name: raw[name] for name in HELD_EXTRA_FIELDS if name in raw}
    if held and len(held) != len(HELD_EXTRA_FIELDS):
        raise ValueError('partial held-item layout: refused')
    raw = {name: value for name, value in raw.items() if name not in held}
    if held and not all(name in raw for name in W17_FIELDS):
        raise ValueError('held item leaves on a layout from before W17: refused')
    w17 = {name: raw[name] for name in W17_FIELDS if name in raw}
    if w17 and len(w17) != len(W17_FIELDS):
        raise ValueError('partial party-order layout: refused')
    raw = {name: value for name, value in raw.items() if name not in w17}
    if w17 and not all(name in raw for name in LOCK_ON_FIELDS):
        raise ValueError('party order on a layout from before W11: refused')
    # A saved root from before PR 2 has no switch-queue suspension fields: neutral defaults (-1, False).
    # Every other field is still required.
    # Such a root also predates attract_source and the TRUANT volatile bit (PR 3): its infatuation relation, if any,
    # is bound once to the then-opposing living active (finite_gameplay_comparison.historical_attract_source), and any
    # living active native Truant holder's TRUANT volatile bit is bound from its old truant_loaf clock
    # (finite_gameplay_comparison.historical_truant_volatile), or the root is refused; the step never rebinds either.
    # Gen 3 W04's four side-condition counters come all together or not at all. A root carrying only some of them (a
    # partial layout, or the current layout with one missing) refuses. A root carrying none must be exactly one of the
    # recognised historical layouts this loader has decoded: finite_gameplay_comparison.PRE_SIDE_CONDITION_FIELDS (the
    # complete layout before W04), PRE_SUSPENSION_FIELDS, or PRE_SUSPENSION_FIELDS with the two queue leaves (the
    # defaults above and the historical source binding below fill the rest). Only those gain the four counters as zero
    # (no condition could be up before W04).
    # Gen 3 batch W03b's saved random_power copy (finite_gameplay_comparison.RANDOM_POWER_FIELDS) exists only in the
    # current layout: a root carrying it must also carry the four W04 counters (otherwise it is an old layout with a leaf it
    # never had: refused). A root without it is one of the layouts below, all from before W03b, and gains it as zero (no
    # earlier engine dispatched Psywave, the copy's only reader).
    # Gen 3 wave-1 integration (W13 binding): W13's saved residual_ties copy (finite_gameplay_comparison.
    # RESIDUAL_TIES_FIELDS, [8] per root) exists only in the current layout: a root carrying it must also carry W03b's
    # random_power copy (otherwise it is an older layout with a leaf it never had: refused). A root without it is the
    # complete W03b layout or older, and gains all eight columns as zero (no earlier engine admitted Ingrain, Nightmare or
    # Ghost Curse, the copy's only readers, and NIGHTMARE / CURSED did not exist before W13).
    # Gen 3 batch W05: W05's saved multihit copy (finite_gameplay_comparison.MULTIHIT_FIELDS, [2,20] per root) exists only
    # from the W05 layout on: a root carrying it must also carry W13's residual_ties copy (otherwise it is an older layout
    # with a leaf it never had: refused), and the copy is validated on its own (finite_gameplay_comparison.multihit_bank:
    # exactly [2,20], integral cells, each column within multihit.MULTIHIT_BOUNDS), so a malformed current root refuses and
    # is never decoded as an older one. A root without it is the complete W13 layout or older, and gains the neutral zero
    # bank (no earlier engine ran a multi-hit member's hit loop, the copy's only reader).
    # Gen 3 batch W08: the four delayed-attack slot leaves and the saved delayed_accuracy copy (finite_gameplay_comparison.
    # FUTURE_ATTACK_FIELDS, [2] each per root) come all together, on a root that carries W05's multihit copy, or not at all
    # (then both slots are empty: no earlier engine admitted Future Sight or Doom Desire). Gen 3 batch W12: the action count
    # (ACTIVE_MOVE_ACTIONS_FIELDS) exists only on a root that carries W08's five leaves; a root without it gains zero (no
    # earlier engine admitted Fake Out, its only reader). Gen 3 batch W16: W16's Stockpile layers (STOCKPILE_FIELDS, [2][6]
    # per root, each in [0, 3]) exist only on a root carrying W12's action count; a root without them gains zero. Gen 3
    # batch W06 (M03): the ten lock leaves (state.LOCK_SLOT_LEAVES, LOCK_MON_LEAVES and lock_fatigue_draws) come all
    # together or not at all, and only on a root carrying W16's Stockpile layers; a root without them gains them neutral
    # (refusing live charge_move AND recharge_counter on one mon). Gen 3 batch W19 (wave 6): the immutable constructor
    # `nature` and the saved item_pick copy (finite_gameplay_comparison.ITEM_PICK_FIELDS) come together or not at all, and
    # exist only on a root carrying W06's lock leaves; a root without them gains both as zero, refusing by name
    # (HISTORICAL_I2_NATURE_UNAVAILABLE) if any member holds an I2 berry.
    # Gen 3 batch W10 (wave 7): the three restriction leaves (finite_gameplay_comparison.RESTRICTION_FIELDS, [2,6] int32
    # per root) come all together or not at all, and only on a root carrying W19's leaves (otherwise an older layout with
    # leaves it never had: refused). A root without them is W19's complete layout or older and gains them as zero, which is
    # exact only when no restriction was live: a root carrying any disabled slot (P11: the recorded id cannot be rebuilt
    # from slots) or any of bits 20-22 refuses by name.
    # Gen 3 batch W11 (M09a): the two Lock-On leaves (finite_gameplay_comparison.LOCK_ON_FIELDS, [2,6] each) come both or
    # neither, and exist only in the current layout: a root carrying them must also carry W10's three leaves (otherwise an
    # older layout with leaves it never had: refused). A root without them is the complete W10 layout or older and gains the
    # empty pair (counter 0, target -1; no earlier engine admitted Lock-On or Mind Reader), unless its volatile carries the
    # LOCK_ON bit, which would need a real value and refuses (finite_gameplay_comparison.LOCK_ON_HISTORICAL_REFUSAL).
    # The gates run newest generation first and each reads the leaves the root itself carries: a filled default is only
    # added after its own generation's gate, so it never satisfies a newer generation's predecessor check.
    from .finite_gameplay_comparison import (ACTIVE_MOVE_ACTIONS_FIELDS, FUTURE_ATTACK_FIELDS, ITEM_PICK_BOUND,
                                             ITEM_PICK_FIELDS, LOCK_ON_BIT, LOCK_ON_FIELDS, LOCK_ON_HISTORICAL_REFUSAL,
                                             MULTIHIT_FIELDS, MULTIHIT_SHAPE, PRE_SIDE_CONDITION_FIELDS,
                                             PRE_SUSPENSION_FIELDS, RANDOM_POWER_FIELDS, RESIDUAL_TIES_FIELDS,
                                             RESTRICTION_BITS, RESTRICTION_FIELDS, SIDE_CONDITION_FIELDS,
                                             STOCKPILE_FIELDS, STOCKPILE_MAX_LAYERS, SUSPENSION_QUEUE_FIELDS,
                                             check_future_slots, integral_cells, multihit_bank, no_active_move_actions,
                                             no_future_attack, refuse_historical_i2, refuse_unverified_i2_nature,
                                             wave3_leaf)
    from .state import LOCK_MON_LEAVES, LOCK_SLOT_LEAVES
    lock_leaves = (*LOCK_SLOT_LEAVES, *LOCK_MON_LEAVES, 'lock_fatigue_draws')
    locks = [name for name in LOCK_ON_FIELDS if name in raw]
    if locks and len(locks) != len(LOCK_ON_FIELDS):
        raise ValueError('partial Lock-On layout: refused')
    restricted = [name for name in RESTRICTION_FIELDS if name in raw]
    if restricted and len(restricted) != len(RESTRICTION_FIELDS):
        raise ValueError('partial restriction layout: refused')
    if locks:
        if not restricted:
            raise ValueError('Lock-On leaves on a layout from before W10: refused')
    else:
        if 'volatile' in raw and np.any(np.asarray(raw['volatile'], dtype=np.int64) & LOCK_ON_BIT):
            raise ValueError(LOCK_ON_HISTORICAL_REFUSAL)
        raw = {**raw, 'lock_on_counter': [[0] * 6, [0] * 6], 'lock_on_target': [[-1] * 6, [-1] * 6]}
    if restricted:
        if not all(name in raw for name in ITEM_PICK_FIELDS):
            raise ValueError('restriction leaves on a layout from before W19: refused')
    else:
        if 'disabled' in raw and np.any(np.asarray(raw['disabled'], dtype=bool)):
            raise ValueError('historical disabled slot without a recorded disable_move (P11): refused')
        if 'volatile' in raw and np.any(np.asarray(raw['volatile'], dtype=np.int64) & RESTRICTION_BITS):
            raise ValueError('historical torment/imprison/grudge bit (20-22) predates W10: refused')
        raw = {**raw, **{name: [[0] * 6, [0] * 6] for name in RESTRICTION_FIELDS}}
    w19 = [name for name in ITEM_PICK_FIELDS if name in raw]
    if w19:
        if len(w19) != len(ITEM_PICK_FIELDS):
            raise ValueError('partial W19 nature / item_pick layout: refused')
        if not all(name in raw for name in lock_leaves):
            raise ValueError('W19 nature / item_pick copy on a layout from before W06: refused')
        pick = raw['item_pick_draws']
        if (not integral_cells(pick) or np.asarray(pick).shape != (2,) or np.any(np.asarray(pick) < 0)
                or np.any(np.asarray(pick) >= ITEM_PICK_BOUND)):
            raise ValueError('actual state shape/type changed: item_pick_draws')
        nature = raw['nature']
        if not integral_cells(nature) or np.asarray(nature).shape != (2, 6):
            raise ValueError('actual state shape/type changed: nature')
        if 'item' in raw:
            # A stored nature is verified as the constructor verifies it, wherever the item table is available.
            values = {'item': np.asarray([raw['item']]), 'nature': np.asarray([nature])}
            if last_item:
                values['last_item'] = np.asarray([last_item['last_item']])
            refuse_unverified_i2_nature(values, i2_table)
    else:
        if 'item' in raw:
            refuse_historical_i2({'item': np.asarray([raw['item']])}, i2_table)
        raw = {**raw, 'nature': [[0] * 6, [0] * 6], 'item_pick_draws': [0, 0]}
    lock_present = [name for name in lock_leaves if name in raw]
    if lock_present:
        if len(lock_present) != len(lock_leaves):
            raise ValueError('partial M03 lock layout: refused')
        if not all(name in raw for name in STOCKPILE_FIELDS):
            raise ValueError('M03 lock leaves on a layout from before W16: refused')
    else:
        if 'charge_move' in raw and 'recharge_counter' in raw and np.any(
                (np.asarray(raw['charge_move']) > 0) & (np.asarray(raw['recharge_counter']) > 0)):
            raise ValueError('ambiguous historical lock order: live charge and recharge on one mon refused')
        slot = np.zeros((2, 6, 5), np.int32).tolist(); mon = np.zeros((2, 6), np.int32).tolist()
        raw = {**raw, **{name: slot for name in LOCK_SLOT_LEAVES}, **{name: mon for name in LOCK_MON_LEAVES},
               'bide_source': np.full((2, 6), -1, np.int32).tolist(), 'lock_fatigue_draws': [0, 0]}
    present = [name for name in SIDE_CONDITION_FIELDS if name in raw]
    if present and len(present) != len(SIDE_CONDITION_FIELDS):
        raise ValueError('partial side-condition layout: refused')
    if any(name in raw for name in STOCKPILE_FIELDS):
        if not all(name in raw for name in ACTIVE_MOVE_ACTIONS_FIELDS):
            raise ValueError('stockpile layers on a layout from before W12: refused')
        for name in STOCKPILE_FIELDS:
            layers = np.asarray(raw[name])
            if (layers.shape != (2, 6) or layers.dtype.kind not in 'iu' or np.any(layers < 0)
                    or np.any(layers > STOCKPILE_MAX_LAYERS)):
                raise ValueError('stockpile layers outside [0, 3]: refused')
    else:
        raw = {**raw, **{name: [[0] * 6, [0] * 6] for name in STOCKPILE_FIELDS}}
    delayed = [name for name in FUTURE_ATTACK_FIELDS if name in raw]
    if delayed and len(delayed) != len(FUTURE_ATTACK_FIELDS):
        raise ValueError('partial delayed-attack layout: refused')
    if any(name in raw for name in ACTIVE_MOVE_ACTIONS_FIELDS):
        if not delayed:
            raise ValueError('active_move_actions on a layout from before W08: refused')
        raw = {**raw, **{name: wave3_leaf(name, [raw[name]])[0].tolist() for name in ACTIVE_MOVE_ACTIONS_FIELDS}}
    else:
        raw = {**raw, **{name: value[0].tolist() for name, value in no_active_move_actions().items()}}
    if delayed:
        if not all(name in raw for name in MULTIHIT_FIELDS):
            raise ValueError('delayed-attack leaves on a layout from before W05: refused')
        raw = {**raw, **{name: wave3_leaf(name, [raw[name]])[0].tolist() for name in FUTURE_ATTACK_FIELDS}}
        check_future_slots(raw)
    else:
        raw = {**raw, **{name: value[0].tolist() for name, value in no_future_attack().items()}}
    if any(name in raw for name in MULTIHIT_FIELDS):
        if not all(name in raw for name in RESIDUAL_TIES_FIELDS):
            raise ValueError('multihit copy on a layout from before W13: refused')
        raw = {**raw, **{name: multihit_bank([raw[name]])[0].tolist() for name in MULTIHIT_FIELDS}}
    else:
        raw = {**raw, **{name: np.zeros(MULTIHIT_SHAPE, np.int32).tolist() for name in MULTIHIT_FIELDS}}
    if any(name in raw for name in RESIDUAL_TIES_FIELDS):
        if not all(name in raw for name in RANDOM_POWER_FIELDS):
            raise ValueError('residual_ties copy on a layout from before W03b: refused')
    else:
        raw = {**raw, **{name: [0] * 8 for name in RESIDUAL_TIES_FIELDS}}
    if any(name in raw for name in RANDOM_POWER_FIELDS):
        if not present:
            raise ValueError('random_power copy on a layout from before W04: refused')
    else:
        raw = {**raw, **{name: [0, 0] for name in RANDOM_POWER_FIELDS}}
    if present:
        # The current layout: every other leaf is required too (no queue default or historical source binding).
        missing = sorted(PRE_SIDE_CONDITION_FIELDS - set(raw))
        if missing:
            raise KeyError(missing[0])
    else:
        missing = sorted(PRE_SUSPENSION_FIELDS - set(raw))
        if missing:
            raise KeyError(missing[0])   # a required leaf, as indexing it below always raised
        if set(raw) - set((*RANDOM_POWER_FIELDS, *RESIDUAL_TIES_FIELDS, *MULTIHIT_FIELDS, *FUTURE_ATTACK_FIELDS,
                           *ACTIVE_MOVE_ACTIONS_FIELDS, *STOCKPILE_FIELDS, *lock_leaves, *ITEM_PICK_FIELDS,
                           *RESTRICTION_FIELDS, *LOCK_ON_FIELDS)) not in (
                PRE_SIDE_CONDITION_FIELDS, PRE_SUSPENSION_FIELDS, PRE_SUSPENSION_FIELDS | frozenset(SUSPENSION_QUEUE_FIELDS)):
            raise ValueError('saved root is not a recognised historical layout: refused')
        raw = {**raw, **{name: [0, 0] for name in SIDE_CONDITION_FIELDS}}
    if 'attract_source' not in raw:
        from .finite_gameplay_comparison import historical_attract_source, historical_truant_volatile
        historical = {name: np.asarray([raw[name]]) for name in
            ('volatile', 'truant_loaf', 'active', 'hp', 'ability', 'base_ability', 'transformed',
             'pending_residual', 'forced_switch', 'entry_pending', 'baton_pass') if name in raw}
        source = historical_attract_source(historical)
        volatile = historical_truant_volatile(historical)
        raw = {**raw, 'attract_source': source[0].tolist(), 'volatile': volatile[0].tolist()}
    raw = {**{'queued_switch_target': [-1, -1], 'queued_run_switch': [False, False]}, **raw}
    roster = dict(active=[raw['active']], species=[raw['species']])
    order = (party_order_rows([w17['party_order']], **roster) if w17
             else historical_party_order(roster, installations))
    fury = {name: w17[name] if w17 else no_fury_cutter()[name][0].tolist() for name in FURY_CUTTER_FIELDS}
    held_vals = ({name: held_extra_leaf(name, [held[name]])[0].tolist() for name in HELD_EXTRA_FIELDS} if held
                 else {name: value[0].tolist() for name, value in no_held_extra().items()})
    crit_vals = ({name: crit_third_bank([crit[name]])[0].tolist() for name in CRIT_THIRD_FIELDS} if crit
                 else {name: np.zeros(CRIT_THIRD_SHAPE, np.int32).tolist() for name in CRIT_THIRD_FIELDS})
    last_item_vals = (last_item if last_item else {
        name: value[0].tolist() for name, value in historical_last_item(
            {name: np.asarray([raw[name]]) for name in ('turn', 'entry_pending', 'done')},
            getattr(i2_table, 'consumed', None)).items()})
    copy_vals = (copy_present if copy_present
                 else {name: value[0].tolist() for name, value in no_copy_leaves().items()})
    bounce_vals = (bounce_present if bounce_present
                   else {name: [0, 0] for name in BOUNCE_ACCURACY_FIELDS})
    caller_vals = (caller_present if caller_present
                   else {name: value[0].tolist() for name, value in no_callers().items()})
    raw = {**raw, **fury, 'party_order': order[0].tolist(), **held_vals, **crit_vals, **last_item_vals, **copy_vals,
           **bounce_vals, **caller_vals}
    return BattleState(**{name: np.asarray([raw[name]], dtype=np.uint32 if name in ('keys', 'volatile')
        else np.int32 if name in ('queued_switch_target', 'attract_source', *SIDE_CONDITION_FIELDS, *RANDOM_POWER_FIELDS,
                                  *RESIDUAL_TIES_FIELDS, *MULTIHIT_FIELDS, *FUTURE_ATTACK_FIELDS,
                                  *ACTIVE_MOVE_ACTIONS_FIELDS, *STOCKPILE_FIELDS, *lock_leaves, *ITEM_PICK_FIELDS,
                                  *RESTRICTION_FIELDS, *LOCK_ON_FIELDS, *W17_FIELDS, *HELD_EXTRA_FIELDS,
                                  *CRIT_THIRD_FIELDS, *LAST_ITEM_FIELDS, 'last_used_move', 'conversion_type_draws',
                                  *BOUNCE_ACCURACY_FIELDS, *caller_fields)
        else np.int8 if name in ('mimic_restore', 'pp_ups', 'last_used_type')
        else np.bool_ if name == 'queued_run_switch'
        else None)
        for name in BattleState._fields})


def audit_dispatch(root,context,entry):
    """Retained constructors and native root preflight only; no transition replay."""
    contract(entry)
    if root['source_error'] or root['terminal']:return dispatch('source_failure'),None
    from . import source_provenance as source
    ctor=root['constructor_provenance']
    if set(ctor)!={f.name for f in fields(source.ConstructorProvenance)}:
        return dispatch('refused'),None
    original=source.ConstructorProvenance(**{k:mapping._freeze(v) for k,v in ctor.items()})
    bound=source.ConstructorContext(**context['context'])
    runtime=source.RuntimeAttestation(**context['runtime'])
    metadata=bound.metadata();raw=root['state'];registered=entry['constructor_provenance']
    if (context['root_start']!=registered['root_start']
            or _canonical(context['runtime'])!=_canonical(registered['runtime'])
            or bound.catalog_sha256!=source._sha(registered['catalog'])
            or bound.pool_sha256!=entry['pool_sha256']):
        raise ValueError('AUDIT_CONTEXT_DIFFERS_FROM_REGISTERED_ENTRY')
    if (root['constructor_context_sha256']!=bound.sha256
            or original.root_id!=context['root_start']+root['slot']
            or tuple(root['teams'])!=original.team_indices):
        raise ValueError('AUDIT_ORIGINAL_ROOT_BINDING_CHANGED')
    source._context(bound,runtime)
    values=asdict(original);digest=values.pop('sha256')
    if source._sha(values)!=digest:raise ValueError('AUDIT_ORIGINAL_PROVENANCE_CHANGED')
    initial=dict(original.initial_fields)
    if any(mapping._freeze(raw[name])!=initial[name] for name in source._IMMUTABLE_FIELDS):
        raise ValueError('AUDIT_IMMUTABLE_CONSTRUCTOR_IDENTITY_CHANGED')
    if raw['pending_residual']:return dispatch('conditional'),None
    from .transition import tables_from_metadata
    # Gen 3 batch W19: the engine's item table is passed so a historical root (no stored nature) holding an I2 berry
    # refuses by name instead of decoding with an invented nature.
    tables=tables_from_metadata(metadata)
    batched=_batched(raw,i2_table=tables.items)
    current=source.native_input_with_provenance(batched,0,metadata,provenance=original,context=bound,
        runtime=runtime,expected_root_id=original.root_id,expected_pool_sha256=entry['pool_sha256'])
    if isinstance(current,mapping.Refused):return dispatch('refused'),None
    domain=ordinary.root_domain(current,tuple(root['actions']))
    if not domain['supported']:
        return dict(dispatch('legacy'),native_domain_refusal=domain['reason']),None
    plan=ordinary_plan(batched,tuple(root['actions']),tables,metadata,current,entry)
    return dispatch('ordinary_carry'),plan
