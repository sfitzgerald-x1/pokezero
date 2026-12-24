"""Invoke the reviewed constructor comparator on actual saved GPU packets.

No state constructor/transition, checkpoint or model is called. JSON arrays are
decoded from the original initial packet. Missing packets stay UNKNOWN. Native
Showdown execution occurs only when the explicit command is run by its owner.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from . import finite_stream_comparison as comparison
from .state import BattleState


def champion_feature_masks(masks):
    """Translate the checkpoint metadata alias to the public encoder field."""
    from pokezero.observation import ObservationFeatureMasks
    return ObservationFeatureMasks(**{
        'opponent_tendency_stats_block' if name == 'stats_block' else name: value
        for name, value in masks.items()})


def champion_env_config(*, showdown_root, node, vocabulary, masks):
    from pokezero.showdown import V4_REPLAY_OBSERVATION_SPEC
    return comparison.LocalShowdownConfig(showdown_root=showdown_root, node_binary=node,
        observation_spec=V4_REPLAY_OBSERVATION_SPEC, category_vocab=vocabulary,
        feature_masks=champion_feature_masks(masks), set_belief_source=True)


def captured_observations(measured, index, count):
    result = [None, None]
    owners = measured.get('initial_owner_observations')
    if isinstance(owners, list) and len(owners) == 2:
        for side, owner in enumerate(owners):
            admitted = np.asarray(owner.get('admitted', []))
            if admitted.shape != (count,) or admitted.dtype != np.bool_ or not admitted[index]:
                continue
            try:
                result[side] = {name:np.asarray(owner[name], dtype=np.float32 if name == 'numeric_features'
                    else np.bool_ if name.endswith('mask') else np.int32)[index:index+1] for name in comparison.SHAPES}
            except (KeyError, ValueError, TypeError):
                pass
    return result


def reprocess_saved(measurement_bytes, native_result_bytes, catalog, *, expected_measurement_sha256,
                    expected_native_result_sha256, env_config):
    """Correct references using immutable saved evidence; never invoke Native.

    Original state-agreement judgments and team/root order are reused. This is
    offline reprocessing of literal owning captures, not another attempted cell.
    """
    for payload, expected in ((measurement_bytes, expected_measurement_sha256),
            (native_result_bytes, expected_native_result_sha256)):
        if type(payload) is not bytes or hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError('original saved artifact SHA256 changed')
    measured, native = json.loads(measurement_bytes), json.loads(native_result_bytes)
    cohort, originals = measured['cohort'], native['rows']
    ids = [row['stream_id'] for row in cohort]
    if (not ids or any(type(value) is not int for value in ids) or len(ids) != len(set(ids))
            or len(ids) != measured['original_denominator'] or len(originals) != len(ids)
            or type(measured.get('runtime_binding')) is not str or not measured['runtime_binding']
            or native.get('schema') != comparison.SCHEMA
            or native.get('measurement_file_sha256') != expected_measurement_sha256
            or native.get('source_measurement_binding') != measured.get('runtime_binding')
            or [row.get('root_id') for row in originals] != ids
            or any(row.get('team_indices') != selected['team_indices'] for row, selected in zip(originals, cohort))):
        raise ValueError('same original measurement, Native artifact and complete ordered roster required')
    captures = measured['initial_frame_input_witness']
    capture = tuple(np.asarray(captures[name]) for name in ('owner_full_words', 'owner_full_valid', 'owner_full_more'))
    if any(value.shape[0] != len(ids) for value in capture):
        raise ValueError('original complete engine FULL capture required')
    rows = []
    for index, original in enumerate(originals):
        lines = original.get('native_owner_lines')
        if (type(lines) is not list or len(lines) != 2 or any(type(owner) is not list or not owner
                or any(type(line) is not str for line in owner) for owner in lines)
                or original.get('state_status') not in ('AGREE', 'DIVERGE', 'UNKNOWN')):
            raise ValueError('literal preserved original two-owner Native captures and state judgment required')
        if type(original.get('native_seed')) is not int or not 0 <= original['native_seed'] < 2**31:
            raise ValueError('original recorded Native seed required; never invent one')
        row = deepcopy(original)
        row['original_row_sha256'] = comparison._sha(original)
        row['original_owners_sha256'] = comparison._sha(row.pop('owners', []))
        row['owners'] = []
        actual = captured_observations(measured, index, len(ids))
        for owner in range(2):
            reference = receipt = None
            reference_error = None
            if actual[owner] is not None:
                try:
                    reference, receipt = comparison.owning_python_reference.observe_owner(env_config,
                        lines[owner], owner=('p1','p2')[owner], battle_id=f'saved-constructor-{ids[index]}',
                        stream_id=ids[index], seed=original['native_seed'])
                except Exception as error:
                    reference_error = dict(type=type(error).__name__, message=str(error))
            try:
                compared = comparison.compare_owner(lines[owner], tuple(part[index, owner] for part in capture),
                    catalog, constructor=True, actual_observation=None if actual[owner] is None else
                    {name:value[0] for name,value in actual[owner].items()}, reference_observation=reference)
            except Exception as error:
                compared = dict(status='UNKNOWN', error=dict(type=type(error).__name__, message=str(error)),
                    columns=dict(status='UNKNOWN', reason='REFERENCE_COMPARISON_ERROR'))
            if reference_error is not None:
                compared['columns'] = dict(status='UNKNOWN', reason='OWNING_PYTHON_REFERENCE_REFUSED', detail=reference_error)
            if receipt is not None:
                compared['python_reference'] = receipt
            row['owners'].append(compared)
        rows.append(row)
    return dict(schema=comparison.SCHEMA, scope='SAVED_ACTUAL_OWNING_REFERENCE_REPROCESS_NO_NEW_NATIVE',
        source_measurement_binding=measured.get('runtime_binding'), measurement_file_sha256=expected_measurement_sha256,
        original_native_result_sha256=expected_native_result_sha256,
        original_native_summary_sha256=comparison._sha(native['summary']),
        original_state_judgments_reused=True, new_native_calls=0, rows=rows,
        summary=comparison.reduce_cohort(rows, root_ids=ids))


_NO_I2_TABLE = object()


def _saved_i2_table(pool):
    """Gen 3 batch W19: the engine's I2 item columns for a legacy packet's decode, built from the saved measurement's own
    constructor pool metadata (the vocabulary the packet's item ids index). Returns None when no pool is supplied (an
    offline fixture whose constructor call is stubbed; restore_state then checks nothing, the same no-table path as
    ordinary_panel._batched(raw)) and _NO_I2_TABLE when a pool is supplied but its metadata cannot establish I2
    eligibility (no item vocabulary, or a nature vocabulary that is not Gen 3): such a legacy row is refused as UNKNOWN by
    name, never decoded with an invented nature."""
    if pool is None:
        return None
    from . import berries
    try:
        if callable(getattr(pool, 'metadata', None)):
            # source_provenance.ConstructorPool (the production path, main() below).
            metadata = pool.metadata()
            vocab = metadata.get('vocabulary') if isinstance(metadata, dict) else None
            if not isinstance(vocab, dict) or 'items' not in vocab:
                return _NO_I2_TABLE
            return berries.i2_columns(vocab)
        # A packed pool mapping carrying team_pool's metadata_utf8.
        table = berries.i2_columns_from_pool(pool)
        return _NO_I2_TABLE if table is None else table
    except (ValueError, TypeError, KeyError, AttributeError):
        return _NO_I2_TABLE


def _saved_consumed(pool):
    """Gen 3 batch W24: the last_item provenance for a legacy packet's decode, from the saved measurement's own
    constructor pool vocabulary: [I] bool, True for each item vocabulary name some handler eats or uses
    (item_transfer.CONSUMED_ITEMS, the items.ItemTable.consumed column). None when no pool is supplied or its metadata
    names no item vocabulary: restore_state then has no inactive-history provenance and zero-fills last_item only for a
    genuinely fresh initialisation (finite_gameplay_comparison.zero_last_item_history), refusing every other legacy row."""
    if pool is None:
        return None
    from . import item_transfer
    try:
        if callable(getattr(pool, 'metadata', None)):
            metadata = pool.metadata()
        elif 'metadata_utf8' in pool:
            metadata = json.loads(bytes(np.asarray(pool['metadata_utf8'], np.uint8)).decode())
        else:
            return None
        vocab = metadata.get('vocabulary') if isinstance(metadata, dict) else None
        if not isinstance(vocab, dict) or 'items' not in vocab:
            return None
        return np.asarray([name in item_transfer.CONSUMED_ITEMS for name in vocab['items']], np.bool_)
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def compare_saved(measured, pool, catalog, *, showdown_root, node, native_seed_start, env_config=None,
                  original_ivs=None):
    from .finite_gameplay_comparison import (ACTIVE_MOVE_ACTIONS_FIELDS, CRIT_THIRD_FIELDS, FRESH_CONSTRUCTION,
                                             FUTURE_ATTACK_FIELDS, FUTURE_SLOT_FIELDS, HELD_EXTRA_FIELDS,
                                             HISTORICAL_I2_NATURE_UNAVAILABLE, HISTORICAL_LAST_ITEM_UNAVAILABLE,
                                             MULTIHIT_FIELDS, PARTY_ORDER_FIELDS,
                                             STATE_FIELDS, STATE_SCHEMAS, check_future_slots, crit_third_bank,
                                             held_extra_leaf, missing_saved_cure, multihit_bank, party_order_rows,
                                             refuse_unverified_i2_nature, restore_state, wave3_leaf)

    if original_ivs is not None and original_ivs.pool_sha256 != measured.get('pool_receipt', {}).get('pool_sha256'):
        raise ValueError('saved measurement original pool binding differs')
    cohort = measured['cohort']
    ids = [row['stream_id'] for row in cohort]
    if (len(cohort) != measured['original_denominator'] or len(set(ids)) != len(ids)
            or any(type(value) is not int for value in ids)):
        raise ValueError('complete original finite cohort required')
    state_packet = measured.get('initial_engine_state')
    witness = measured.get('initial_frame_input_witness')
    required = ('owner_full_words', 'owner_full_valid', 'owner_full_more')
    if (not isinstance(state_packet, dict) or set(state_packet) not in STATE_SCHEMAS
            or not isinstance(witness, dict) or any(name not in witness for name in required)):
        rows = [dict(root_id=value, state_status='UNKNOWN', owners=[],
            error=dict(type='MISSING_ACTUAL_CONSTRUCTOR_CAPTURE',
                message='Original state and both owner FULL captures are required; no replay or inference.')) for value in ids]
        return dict(schema=comparison.SCHEMA, rows=rows, summary=comparison.reduce_cohort(rows, root_ids=ids))
    # Direct decode only: never empty_state/state_from_pool/initialize/step.
    arrays = {name:np.asarray(value) for name,value in state_packet.items()}
    capture = tuple(np.asarray(witness[name]) for name in required)
    if any(value.shape[0] != len(ids) for value in (*arrays.values(), *capture)):
        raise ValueError('original saved constructor batch shape required')
    # Gen 3 batch W05: a packet carrying the saved multihit copy is a complete layout from W05 on (STATE_SCHEMAS admits the
    # leaf in no other), and the copy is validated on its own for the whole batch: exactly [B,2,20], integral cells, each
    # column within multihit.MULTIHIT_BOUNDS (finite_gameplay_comparison.multihit_bank). A malformed packet refuses here;
    # it is never decoded as an older layout.
    for name in MULTIHIT_FIELDS:
        if name in state_packet:
            multihit_bank(state_packet[name], batch=len(ids))
    # Gen 3 batches W08 and W12: the same whole-batch validation of the delayed-attack leaves and the action count, and
    # the slot leaves' agreement with each other.
    for name in FUTURE_ATTACK_FIELDS + ACTIVE_MOVE_ACTIONS_FIELDS:
        if name in state_packet:
            wave3_leaf(name, state_packet[name], batch=len(ids))
    if set(FUTURE_SLOT_FIELDS) <= set(state_packet):
        check_future_slots(state_packet)
    # Gen 3 batch W17: a packet carrying party_order validates it on its own too (party_order_rows).
    for name in PARTY_ORDER_FIELDS:
        if name in state_packet:
            party_order_rows(state_packet[name], arrays['active'], arrays['species'], batch=len(ids))
    # Gen 3 batch W21: likewise its two leaves.
    for name in HELD_EXTRA_FIELDS:
        if name in state_packet:
            held_extra_leaf(name, state_packet[name], batch=len(ids))
    # Gen 3 batch W18: a packet carrying the saved crit_third copy is validated alike: exactly [B,2,6],
    # integral cells in [0, 3) (finite_gameplay_comparison.crit_third_bank), never decoded as an older layout.
    for name in CRIT_THIRD_FIELDS:
        if name in state_packet:
            crit_third_bank(state_packet[name], batch=len(ids))
    # Every accepted layout other than the current one, including the complete Wave 12 layout before Gen 3 W25's six
    # caller leaves (PRE_CALLER_FIELDS; restore_state adds no_callers), the complete Wave 11 layout before Gen 3 W27's saved
    # bounce_accuracy copy (PRE_BOUNCE_ACCURACY_FIELDS; restore_state adds no_bounce_accuracy), the complete Wave 10 layout before Gen 3 W26's five
    # copy/conversion leaves (PRE_COPY_FIELDS; restore_state adds no_copy_leaves), the complete Wave 9 layout before W24's
    # last_item (PRE_LAST_ITEM_FIELDS), the complete W21 layout before Gen 3 W18's saved crit_third copy
    # (PRE_CRIT_THIRD_FIELDS), the complete W17 layout before Gen 3 W21's two I4 leaves (PRE_HELD_EXTRA_FIELDS), the
    # complete Wave 7 layout before Gen 3 W17's leaves (PRE_PARTY_ORDER_FIELDS), the complete W10 layout before W11's
    # Lock-On leaves (PRE_LOCK_ON_FIELDS), the complete Wave 6 layout before W10's restriction leaves
    # (PRE_RESTRICTION_FIELDS), the complete Wave 5 layout before Gen 3 W19's nature and saved item_pick copy
    # (PRE_ITEM_PICK_FIELDS), the complete Wave 4 layout before W06's lock leaves (PRE_LOCK_FIELDS, filled neutral or
    # refused by historical_lock_order), the complete W12 layout before W16's Stockpile layers (PRE_STOCKPILE_FIELDS), the
    # complete W08 layout before W12's action count (PRE_ACTIVE_MOVE_ACTIONS_FIELDS), the complete W05 layout before W08's
    # delayed-attack leaves (PRE_FUTURE_ATTACK_FIELDS), the complete W13 layout before Gen 3 W05's saved multihit copy
    # (PRE_MULTIHIT_FIELDS), the complete W03b layout before Gen 3 W13's saved residual_ties copy
    # (PRE_RESIDUAL_TIES_FIELDS), the complete W04 layout before W03b's saved random_power copy (PRE_RANDOM_POWER_FIELDS)
    # and the complete layout before W04's side-condition counters (PRE_SIDE_CONDITION_FIELDS), is restored by
    # restore_state, which alone zero-fills those leaves; a partial layout, the current layout with a field missing, or an
    # older layout carrying later-wave leaves is not in STATE_SCHEMAS and was refused above. `initial_engine_state` is the
    # measurement's constructor capture, before any decision, so an older layout's installation history is proved empty
    # here (FRESH_CONSTRUCTION); no later boundary may claim that.
    legacy = set(state_packet) != STATE_FIELDS
    # Only layouts before the saved Shed Skin bank lack chance operands; a layout from before PR 2's
    # switch-queue suspension leaves lacks only those neutral fields (-1, False) and decodes on closed and suspended turns.
    no_cure = missing_saved_cure(state_packet)
    if legacy and (arrays['pending_residual'].shape != (len(ids),)
            or arrays['pending_residual'].dtype != np.bool_):
        raise ValueError('literal legacy pending-residual flags required')
    # Gen 3 batch W19: a legacy packet from before Wave 6 stored no `nature`. restore_state is given the engine's I2
    # columns from this measurement's own pool, and a root holding an I2 berry (or any pre-W19 root when the supplied
    # pool cannot establish eligibility) stays UNKNOWN by name. A packet that stored its natures (the complete W19 and W10
    # layouts and the current one): where the pool gives the I2 columns, a root holding an I2 berry with an unknown nature
    # on any member stays UNKNOWN under the same name.
    missing_nature = 'nature' not in state_packet
    i2_table = _saved_i2_table(pool)
    # Gen 3 batch W24 (reviewer ruling "refuse unless provenance establishes zero history"): a legacy packet stored no
    # last_item. restore_state zero-fills it only for a fresh initialisation or a vocabulary that names no eaten or used
    # item (this measurement's own pool); every other legacy root stays UNKNOWN by name.
    consumed = _saved_consumed(pool) if legacy else None
    rows = []
    for index, root_id in enumerate(ids):
        values = {name:value[index:index+1] for name,value in arrays.items()}
        if no_cure and arrays['pending_residual'][index]:
            rows.append(dict(root_id=root_id,state_status='UNKNOWN',owners=[],
                error=dict(type='MISSING_SAVED_SHED_SKIN_BLOCK',
                    message='Legacy suspended state has no saved cure roll.')))
            continue
        if missing_nature and i2_table is _NO_I2_TABLE:
            rows.append(dict(root_id=root_id,state_status='UNKNOWN',owners=[],
                error=dict(type=HISTORICAL_I2_NATURE_UNAVAILABLE,
                    message='Legacy state stored no nature and the pool metadata cannot establish I2 eligibility.')))
            continue
        try:
            if not missing_nature and i2_table is not _NO_I2_TABLE:
                refuse_unverified_i2_nature(values, i2_table)
            # Stored natures were checked just above, so only a root without them needs the table again.
            state = (restore_state(values, i2_table=i2_table if missing_nature else None,
                                   installations=FRESH_CONSTRUCTION, consumed=consumed) if legacy
                     else BattleState(**values))
        except ValueError as error:
            named = next((name for name in (HISTORICAL_I2_NATURE_UNAVAILABLE, HISTORICAL_LAST_ITEM_UNAVAILABLE)
                          if str(error).startswith(name)), None)
            if named is None:
                raise
            rows.append(dict(root_id=root_id,state_status='UNKNOWN',owners=[],
                error=dict(type=named, message=str(error))))
            continue
        actual = captured_observations(measured, index, len(ids))
        # B=1 slicing preserves the actual packet and allows each refused owner
        # to remain absent independently. Native seeds retain original ordinal.
        result = comparison.collect_constructors(pool, [cohort[index]['team_indices']],
            state,
            tuple(value[index:index+1] for value in capture), catalog, root_ids=[root_id],
            showdown_root=showdown_root, node=node, native_seed_start=native_seed_start+index,
            env_config=env_config, engine_observations=actual, original_ivs=original_ivs)
        rows.extend(result['rows'])
    return dict(schema=comparison.SCHEMA, scope='SAVED_ACTUAL_CONSTRUCTOR_PACKETS_NO_ENGINE_REPLAY',
        source_measurement_binding=measured.get('runtime_binding'), rows=rows,
        summary=comparison.reduce_cohort(rows, root_ids=ids))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('measurement','vocabulary','showdown-root','out'):
        parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('--team-pool',type=Path)
    parser.add_argument('--native-result',type=Path,help='Reprocess preserved actual Native lines; no Native call')
    parser.add_argument('--measurement-sha256')
    parser.add_argument('--native-result-sha256')
    parser.add_argument('--node',default='node')
    parser.add_argument('--native-seed-start',type=int)
    args=parser.parse_args(argv)
    if args.out.exists():raise FileExistsError(args.out)
    if args.native_result is not None:
        if args.measurement_sha256 is None or args.native_result_sha256 is None:
            parser.error('saved reprocessing requires both original artifact SHA256s')
    elif args.team_pool is None or args.native_seed_start is None:
        parser.error('Native constructor comparison requires original team pool and declared Native seed start')
    # Rebuild only the same original public tables from immutable source/vocab;
    # no checkpoint archive or champion graph is loaded/executed.
    from pokezero.randbat import load_gen3_randbat_source_cached
    from pokezero.dex import load_showdown_dex_cached
    from pokezero.recorded_mirror_roots import CHAMPION_CONTRACT
    from pokezero.category_vocab import CategoryVocabulary
    from . import public_belief, source_provenance, v4_encoder
    raw=args.measurement.read_bytes();measured=json.loads(raw)
    vocabulary=json.loads(args.vocabulary.read_text())
    vocab=CategoryVocabulary(tuple(vocabulary['tokens']),vocabulary['oov_buckets'],vocabulary['aliases'])
    source=load_gen3_randbat_source_cached(args.showdown_root)
    masks=CHAMPION_CONTRACT['feature_masks']
    from .public_moves import checkout_simulator_revision
    catalog=v4_encoder.compile_encoder(public_belief.compile_source(source),
        load_showdown_dex_cached(args.showdown_root),vocab,
        simulator_revision=checkout_simulator_revision(args.showdown_root),checkpoint_sha256=vocabulary['checkpoint_sha256'],feature_masks=masks)
    config=champion_env_config(showdown_root=args.showdown_root,node=args.node,vocabulary=vocab,masks=masks)
    if args.native_result is not None:
        result=reprocess_saved(raw,args.native_result.read_bytes(),catalog,env_config=config,
            expected_measurement_sha256=args.measurement_sha256,expected_native_result_sha256=args.native_result_sha256)
    else:
        pool=source_provenance.load_constructor_pool(args.team_pool)
        original_ivs=comparison.load_original_ivs(args.team_pool,pool,
            expected_pool_sha256=measured['pool_receipt']['pool_sha256'])
        result=compare_saved(measured,pool,catalog,
            showdown_root=args.showdown_root,node=args.node,native_seed_start=args.native_seed_start,
            env_config=config,original_ivs=original_ivs)
    result['measurement_file_sha256']=hashlib.sha256(raw).hexdigest()
    with args.out.open('x') as stream:json.dump(result,stream,sort_keys=True,allow_nan=False)
    print(json.dumps(result['summary'],sort_keys=True,allow_nan=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
