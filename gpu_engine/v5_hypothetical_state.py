"""Pure typed public-world spec -> JAX storage for hypothetical branches.

This does not mint an ordinary driver Session, constructor certificate, or
scientific root. Unsupported state is returned explicitly; no native engine,
model, team generator, or scalar leaf callback is invoked.
"""
from dataclasses import dataclass
import re

import jax.numpy as j
import numpy as np

from pokezero.dex import normalize_id
from pokezero.poke_engine_adapter import BattleSpec
from .state import BattleState, empty_state, LEECH_SEED, DESTINY_BOND, ATTRACT, TRUANT
from . import attract_world_source, party_order as party_orders

PERISH=('perish1','perish2','perish3')   # Showdown never shows perish4 (the use prints a silent perish3)


@dataclass(frozen=True)
class Mapping:
    state: object | None
    refusals: tuple[str, ...]


def active_move_actions_from_lines(lines):
    """Exact per-side current-stint ``runMove`` count (``BattleState.active_move_actions``) from public Showdown lines.

    Matches ``gpu_engine/transition.py`` (M11b.R2, ``sim/battle-actions.ts:274``):
    - resets to 0 on every ``|switch|``, ``|drag|``, or ``|replace|`` for that side;
    - increments at most once per turn per side when an untagged ``|move|`` (excluding ``[from]`` calls such as
      ``[from] Sleep Talk`` or ``[from] Pursuit``), any ``|cant|`` (recharge, sleep, freeze, flinch, paralysis,
      Attract, Truant, Focus Punch, etc.), or an untagged BeforeMove confusion ``-activate`` runs for
      that side's active;
    - a cancelled action (Gen 3 faint before acting), a switch-time ``[from] Pursuit`` interception, or a fresh
      lead adds 0.
    """
    counts = [None, None]
    acted = [False, False]
    for raw in lines:
        p = raw.split('|')
        if len(p) < 2:
            continue
        kind = p[1]
        if kind in ('turn', 'upkeep'):
            acted = [False, False]
            continue
        if kind in ('switch', 'drag', 'replace'):
            if len(p) < 3 or p[2][:2] not in ('p1', 'p2'):
                raise ValueError('public-active-owner-unavailable')
            seat = int(p[2][1]) - 1
            counts[seat] = 0
            acted[seat] = False
            continue
        if kind == 'move' and len(p) >= 4 and p[2][:2] in ('p1', 'p2'):
            if any(token.startswith('[from]') for token in p[4:]):
                continue
            seat = int(p[2][1]) - 1
            if counts[seat] is None:
                raise ValueError('public-active-move-actions-before-arrival')
            if not acted[seat]:
                counts[seat] += 1
                acted[seat] = True
        elif kind == 'cant' and len(p) >= 3 and p[2][:2] in ('p1', 'p2'):
            seat = int(p[2][1]) - 1
            if counts[seat] is None:
                raise ValueError('public-active-move-actions-before-arrival')
            if not acted[seat]:
                counts[seat] += 1
                acted[seat] = True
        elif kind == '-activate' and len(p) >= 4 and p[2][:2] in ('p1', 'p2'):
            if normalize_id(p[3]) == 'confusion' and not any(token.startswith('[from]') for token in p[4:]):
                seat = int(p[2][1]) - 1
                if counts[seat] is not None and not acted[seat]:
                    counts[seat] += 1
                    acted[seat] = True
    if any(value is None for value in counts):
        raise ValueError('public-active-arrival-unavailable')
    return tuple(counts)


STOCKPILE_MOVES = frozenset(('stockpile', 'spitup', 'swallow'))
# Gen 3 batch W06 (M03): every locked/chained move plus Defense Curl. None of their hidden state leaves (locked_move,
# locked_counter, locked_aux, bide_damage, bide_source, locked_stamp, lock_clock, DEFENSE_CURL bit 11) is reconstructed
# from public lines; a non-initial root carrying any of them on either team refuses by name rather than defaulting to 0.
LOCKED_MOVES = frozenset(('thrash', 'outrage', 'petaldance', 'rollout', 'iceball', 'uproar', 'bide', 'defensecurl'))
# Gen 3 batch W07 (M04): the seven generic twoturnmove members (Solar Beam keeps its own public volatile 'solarbeam').
# The host records no volatile for a Fly / Dig / Dive / Bounce / Skull Bash / Razor Wind / Sky Attack -prepare, so a
# non-initial root carrying any of them on either team refuses by name rather than defaulting charge_move to 0.
TWO_TURN_MOVES = frozenset(('fly', 'dig', 'dive', 'bounce', 'skullbash', 'razorwind', 'skyattack'))
# Gen 3 batch W19 (I2): the residual 10/4 berries whose battle requires verified per-member constructor natures.
I2_BERRIES = frozenset(('oranberry', 'sitrusberry', 'figyberry', 'wikiberry', 'magoberry', 'aguavberry', 'iapapaberry'))


def stockpile_layers_from_lines(lines):
    """Exact per-side current-stint Stockpile layers (``BattleState.stockpile_layers`` of the active) from public lines.

    Gen 3 prints every change (data/mods/gen3/moves.ts:591-610), so the count is public:
    - ``|-start|MON|stockpileN`` sets N (1 to 3); ``|-end|MON|Stockpile`` (an executed Spit Up or Swallow) sets 0;
    - every ``|switch|``, ``|drag|``, ``|replace|`` (Baton Pass included: the condition is noCopy) and ``|faint|`` sets 0;
    - a failed or aborted move, or a Sleep Talk whose selected move never executes, prints neither, so the layers stay.
    """
    layers = [None, None]
    for raw in lines:
        p = raw.split('|')
        if len(p) < 2:
            continue
        kind = p[1]
        if kind in ('switch', 'drag', 'replace', 'faint'):
            if len(p) < 3 or p[2][:2] not in ('p1', 'p2'):
                raise ValueError('public-active-owner-unavailable')
            seat = int(p[2][1]) - 1
            if kind == 'faint' and layers[seat] is None:
                raise ValueError('public-stockpile-arrival-unavailable')
            layers[seat] = 0
        elif kind in ('-start', '-end') and len(p) >= 4 and p[2][:2] in ('p1', 'p2'):
            name = normalize_id(p[3])
            if not name.startswith('stockpile'):
                continue
            seat = int(p[2][1]) - 1
            if layers[seat] is None:
                raise ValueError('public-stockpile-arrival-unavailable')
            if kind == '-end' and name == 'stockpile':
                layers[seat] = 0
            elif kind == '-start' and name in ('stockpile1', 'stockpile2', 'stockpile3'):
                layers[seat] = int(name[-1])
            else:
                raise ValueError('public-stockpile-line-unrepresented')
    if any(value is None for value in layers):
        raise ValueError('public-stockpile-arrival-unavailable')
    return tuple(layers)


def map_spec(spec, *, metadata, seed, turn, active_turns, happiness, dex=None, held_volatiles=False, arrays=None, transform_last_moves=None,
             live_types=False, active_move_actions=None, stockpile_layers=None, party_order=None, cursors=()):
    """Trusted lower mapping; the public-root factory supplies source inputs.

    ``party_order``: both sides' current party order (gpu_engine/party_order.py) from the caller's own installation
    evidence. A BattleSpec does not carry it and its active index does not imply it, so a caller without it is refused
    (PARTY_ORDER_UNAVAILABLE), and one that disagrees with the roster or the active is refused (INVALID_PARTY_ORDER).
    ``cursors``: the actual actives where the spec's are only storage cursors (phase_d_tail.mapping_spec).

    ``live_types`` admits an untransformed mon whose types differ from its original static species types (a public Color
    Change ``typechange`` or Forecast forme the CPU materializer applied, engine_world._apply_live_typechange and
    _apply_forecast_types): types are written live and base_types from the original dex row, never from the live value.
    It needs ``dex``. Off, such a mon refuses.

    ``held_volatiles`` maps the public volatiles the engine holds since fidelity A2/M2 instead of refusing them:
    destinybond to the DESTINY_BOND bit (Showdown volatiles.destinybond: presence only, cleared at the holder's next
    move attempt, a switch-out or a faint) and perishN to perish_counter N (volatiles.perishsong.duration: Showdown's
    residual decrements it before printing |-start|X|perishN, so the shown N is the remaining count after a residual;
    the protocol world writes 4 for the silent perish3 of the Song's own turn, phase_d_protocol_world._perish_counts) and
    encore to encore_move = the resolved lock with a placeholder count the protocol world replaces by its posterior draw.
    Attract maps to ATTRACT, and attract_source to the opposing active in this mapping's physical order (both actives
    are alive here; attract_world_source). A caller that restores a fainted cursor afterwards (the protocol tail at
    a replacement request) must bind again: the source is then ambiguous and the world refuses.

    ``arrays``: a host copy of ``empty_state(1, seed=seed)`` (device_public_world_state._empty_arrays with this seed's
    world_keys), or a zero-argument builder of one, called where ``empty_state`` would run (so a bad seed refuses after the
    spec's own refusals, in the same order). The mapping then fills it and returns host NumPy arrays for the caller's one
    device transfer per world. The mapping is the same either way: the same values and dtypes, byte for byte.

    ``turn`` is the displayed public request turn. ORIGINAL BattleState.turn
    counts completed ordinary turns, so its exact value here is turn-1.
    ``active_turns`` and happiness are absent from BattleSpec. They must be
    supplied by actual public arrival/TURN chronology and sampled packed-set
    semantics respectively, never recovered from neural numeric features.

    ``stockpile_layers`` is each active's public Stockpile count (stockpile_layers_from_lines). An empty volatile bag
    does not show zero layers (the readers record no stockpileN), so a non-initial root whose spec carries Stockpile,
    Spit Up or Swallow refuses without it; only an initial root defaults to (0, 0).
    """
    if type(spec) is not BattleSpec:raise ValueError('original typed BattleSpec required')
    sides=(spec.side_one,spec.side_two);reasons=[]
    if spec.terrain!='none' or spec.trick_room:reasons.append('global-field-unrepresentable')
    if type(turn) is not int or turn<1:raise ValueError('literal positive public turn required')
    if len(active_turns)!=2 or any(type(v) is not int or v<0 for v in active_turns):
        raise ValueError('two exact public active-turn counters required')
    if active_move_actions is not None:
        if len(active_move_actions)!=2 or any(type(v) is not int or v<0 for v in active_move_actions):
            raise ValueError('two exact public active-move-action counters required')
        resolved_move_actions=tuple(active_move_actions)
    else:
        noninitial=(turn>1 or any(v>0 for v in active_turns)
                    or any(bool(s.last_used_move) and str(s.last_used_move).startswith('move:') for s in sides)
                    or (transform_last_moves is not None and any(bool(m) for m in transform_last_moves)))
        vocab_moves={normalize_id(name) for name in metadata['vocabulary']['moves']}
        if noninitial and ('fakeout' in vocab_moves or any(
                normalize_id(m.id)=='fakeout' for s in sides for mon in s.pokemon for m in mon.moves)):
            reasons.append('active-move-actions-unavailable')
        resolved_move_actions=(0,0)
    resolved_stockpile=(0,0)
    if stockpile_layers is not None:
        if (not isinstance(stockpile_layers,(tuple,list)) or len(stockpile_layers)!=2
                or any(type(v) is not int or not 0<=v<=3 for v in stockpile_layers)):
            reasons.append('stockpile-layers-invalid')
        else:resolved_stockpile=tuple(stockpile_layers)
    elif turn>1 or any(v>0 for v in active_turns):
        # A transformed mon counts by its copied moves and by its own.
        forms=[form for s in sides for mon in s.pokemon for form in (mon,mon.pre_transform) if form is not None]
        if any(normalize_id(m.id) in STOCKPILE_MOVES for form in forms for m in form.moves):
            reasons.append('stockpile-layers-unavailable')
    noninitial_lock=(turn>1 or any(v>0 for v in active_turns) or any(v>0 for v in resolved_move_actions)
        or any(bool(s.last_used_move) and str(s.last_used_move).startswith('move:') for s in sides)
        or (transform_last_moves is not None and any(bool(m) for m in transform_last_moves)))
    if noninitial_lock:
        forms=[form for s in sides for mon in s.pokemon for form in (mon,mon.pre_transform) if form is not None]
        # Neither BattleSpec side carries the hit history or a possible Baton Pass chain.
        if (any(normalize_id(m.id)=='furycutter' for form in forms for m in form.moves)
                or (transform_last_moves is not None and any(normalize_id(m or '')=='furycutter' for m in transform_last_moves))):
            reasons.append('fury-cutter-chain-unavailable')
        if any(normalize_id(m.id) in LOCKED_MOVES for form in forms for m in form.moves):
            reasons.append('locked-move-state-unavailable')
        if any(normalize_id(m.id) in TWO_TURN_MOVES for form in forms for m in form.moves):
            reasons.append('two-turn-charge-state-unavailable')
    has_i2_berry=any(normalize_id(form.item) in I2_BERRIES for s in sides for mon in s.pokemon
                     for form in (mon,mon.pre_transform) if form is not None and form.item)
    nature_vocab={normalize_id(name):index for index,name in enumerate(metadata['vocabulary'].get('natures',()))}
    if has_i2_berry:
        originals=[mon.pre_transform or mon for s in sides for mon in s.pokemon]
        if not nature_vocab or any(
                not orig.nature or nature_vocab.get(normalize_id(orig.nature),0)<=0 for orig in originals):
            reasons.append('i2-nature-unavailable')
    if len(happiness)!=2 or any(len(values)!=len(side.pokemon) for values,side in zip(happiness,sides)):
        raise ValueError('one packed-set happiness per physical member required')
    for seat,side in enumerate(sides):
        if not 1<=len(side.pokemon)<=6:reasons.append(f'party-size:{seat}')
        if side.force_switch or side.baton_passing or side.slow_uturn_move or side.switch_out_move_second_saved_move:
            reasons.append(f'deferred-or-replacement-phase:{seat}')
        if set(side.side_conditions)-{'spikes','protect','toxic_count'}:reasons.append(f'side-condition:{seat}')
        held={'destinybond','encore','attract',*PERISH} if held_volatiles else set()
        if type(side.active_index) is int and 0<=side.active_index<len(side.pokemon) and side.pokemon[side.active_index].pre_transform is not None:
            held |= {'transformed','typechange'}
        if set(side.volatile_statuses)-{'leechseed','substitute','truant'}-held:reasons.append(f'volatile:{seat}')
        if sum(v in PERISH for v in side.volatile_statuses)>1:reasons.append(f'perish-count:{seat}')
        # The CPU materializer seeds an encored side's clock at its floor of 1 (engine_world); the count is hidden, and the
        # protocol world draws it from the public posterior (phase_d_protocol_world._encore_facts), so only that seed passes.
        clock=dict(side.volatile_status_durations)
        if held_volatiles and 'encore' in side.volatile_statuses and clock.get('encore')==1:clock.pop('encore')
        if clock:reasons.append(f'volatile-clock:{seat}')
        for slot,mon in enumerate(side.pokemon):
            if mon.pre_transform is not None:
                if slot!=side.active_index:reasons.append(f'transformed-bench:{seat}:{slot}')
                if mon.pre_transform.pre_transform is not None:reasons.append(f'nested-transform:{seat}:{slot}')
            else:
                if mon.base_types not in (None,mon.types) and not (live_types and dex is not None):
                    reasons.append(f'transformed-types:{seat}:{slot}')
                if mon.base_ability not in (None,mon.ability):reasons.append(f'copied-ability:{seat}:{slot}')
            if mon.status=='sleep' or mon.rest_turns or mon.rest_sleep_pending_refund or mon.sleep_turns:
                reasons.append(f'sleep-clock:{seat}:{slot}')
            if mon.weight_kg is not None:
                info=None if dex is None else dex.species_info(mon.id)
                if info is None or mon.weight_kg!=info.weight_kg:reasons.append(f'custom-weight:{seat}:{slot}')
    if reasons:return Mapping(None,tuple(reasons))
    if party_order is None:return Mapping(None,(party_orders.UNAVAILABLE,))
    if len(cursors) not in (0,2):raise ValueError('two actual cursors or none required')
    host=arrays is not None
    if callable(arrays):arrays=arrays()
    if not host:
        state=empty_state(1,seed=seed)
        arrays={name:np.array(value,copy=True) for name,value in state._asdict().items()}
    vocab=metadata['vocabulary']
    namespaces={kind:{normalize_id(name):i for i,name in enumerate(vocab[kind])}
        for kind in ('species','types','abilities','items','moves')}
    def identity(kind,value,*,none=False):
        name=normalize_id(value or '')
        if none and name in ('','none','typeless'):return 0
        if name not in namespaces[kind] or namespaces[kind][name]<=0:
            raise ValueError('namespace:'+kind+':'+name)
        return namespaces[kind][name]
    def move_values(moves):
        ids=np.zeros(4,np.int32);pp=np.zeros(4,np.int32);disabled=np.zeros(4,bool);hidden=(0,70)
        if len(moves)>4:raise ValueError('move-count')
        for index,move in enumerate(moves):
            if move.id=='none':
                if move.pp!=0:raise ValueError('absent-move-pp')
                continue
            move_id=normalize_id(move.id)
            hp=re.fullmatch(r'hiddenpower([a-z]+)([0-9]+)',move_id)
            if hp:
                typ,power=hp.groups();power=int(power)
                if not 30<=power<=70:raise ValueError('hidden-power-power')
                hidden=(identity('types',typ),power)
                move_id=next((name for name in ('hiddenpower'+typ,'hiddenpower') if name in namespaces['moves']),move_id)
            ids[index]=identity('moves',move_id)
            if type(move.pp) is not int or not 0<=move.pp<2**31 or type(move.disabled) is not bool:
                raise ValueError('move-pp-or-disabled')
            pp[index]=move.pp;disabled[index]=move.disabled
        return ids,pp,disabled,hidden
    boosts=('attack','defense','special_attack','special_defense','speed','accuracy','evasion')
    statuses={'none':0,'paralyze':1,'burn':2,'poison':3,'toxic':4,'freeze':6}
    try:
        for seat,side in enumerate(sides):
            if type(side.active_index) is not int or not 0<=side.active_index<len(side.pokemon):raise ValueError('active-index')
            active=side.active_index
            if side.pokemon[active].hp<=0:raise ValueError('ordinary-root-active-fainted')
            arrays['active'][0,seat]=active
            arrays['active_turns'][0,seat]=active_turns[seat]
            arrays['active_move_actions'][0,seat]=resolved_move_actions[seat]
            arrays['stockpile_layers'][0,seat,active]=resolved_stockpile[seat]
            if set(side.boosts)-set(boosts):raise ValueError('boost-key')
            for index,key in enumerate(boosts):
                value=side.boosts.get(key,0)
                if type(value) is not int or not -6<=value<=6:raise ValueError('boost-stage')
                arrays['boosts'][0,seat,active,index]=value
            for key,destination in (('spikes','spikes'),):
                value=side.side_conditions.get(key,0)
                if type(value) is not int or not 0<=value<=3:raise ValueError('spikes')
                arrays[destination][0,seat]=value
            protect=side.side_conditions.get('protect',0);toxic=side.side_conditions.get('toxic_count',0)
            if type(protect) is not int or not 0<=protect<2**31 or type(toxic) is not int or not 0<=toxic<=14:
                raise ValueError('public-status-or-stall-clock')
            if type(side.substitute_health) is not int or not 0<=side.substitute_health<=side.pokemon[active].maxhp:
                raise ValueError('substitute-hp')
            if len(side.wish)!=2 or any(type(value) is not int or not 0<=value<2**31 for value in side.wish):raise ValueError('wish-clock')
            arrays['protect_counter'][0,seat,active]=protect
            arrays['status_counter'][0,seat,active]=toxic
            arrays['substitute_hp'][0,seat,active]=side.substitute_health
            if 'leechseed' in side.volatile_statuses:arrays['volatile'][0,seat,active]|=LEECH_SEED
            if held_volatiles and 'destinybond' in side.volatile_statuses:arrays['volatile'][0,seat,active]|=DESTINY_BOND
            if held_volatiles and 'attract' in side.volatile_statuses:arrays['volatile'][0,seat,active]|=ATTRACT
            for name in PERISH:
                if held_volatiles and name in side.volatile_statuses:arrays['perish_counter'][0,seat,active]=int(name[-1])
            has_truant='truant' in side.volatile_statuses
            arrays['truant_loaf'][0,seat,active]=has_truant
            if has_truant:arrays['volatile'][0,seat,active]|=TRUANT
            arrays['wish_counter'][0,seat],arrays['wish_amount'][0,seat]=side.wish
            for slot,mon in enumerate(side.pokemon):
                if any(type(value) is not int for value in (mon.level,mon.hp,mon.maxhp,mon.attack,
                        mon.defense,mon.special_attack,mon.special_defense,mon.speed)):
                    raise ValueError('noninteger-mon-field')
                if not 1<=mon.level<=100 or not 0<=mon.hp<=mon.maxhp or mon.maxhp<=0:
                    raise ValueError('mon-level-or-hp')
                values=(mon.maxhp,mon.attack,mon.defense,mon.special_attack,mon.special_defense,mon.speed)
                if any(value<=0 or value>=2**31 for value in values):raise ValueError('mon-stats')
                address=(0,seat,slot)
                original=mon.pre_transform or mon
                arrays['species'][address]=identity('species',original.id)
                arrays['level'][address]=mon.level
                arrays['hp'][address]=mon.hp;arrays['max_hp'][address]=mon.maxhp
                arrays['stats'][address]=values
                arrays['ability'][address]=identity('abilities',mon.ability,none=True)
                arrays['base_ability'][address]=identity('abilities',mon.base_ability or mon.ability,none=True)
                arrays['item'][address]=identity('items',mon.item,none=True)
                if has_i2_berry and 'nature' in arrays:
                    arrays['nature'][address]=nature_vocab[normalize_id(original.nature)]
                if mon.status not in statuses:raise ValueError('status:'+mon.status)
                arrays['status'][address]=statuses[mon.status]
                if mon.gender not in (None,'M','F','N'):raise ValueError('gender')
                # None is genuinely unknown; no fabricated gender draw.
                arrays['gender'][address]={None:-1,'N':0,'M':1,'F':2}[mon.gender]
                if not 1<=len(mon.types)<=2:raise ValueError('type-count')
                arrays['types'][address]=[identity('types',value,none=True) for value in mon.types]+[0]*(2-len(mon.types))
                # A public Color Change can replace mon.types while the older
                # materializer leaves base_types=None. Never seal that live
                # replacement as constructor identity. The original static dex
                # supplies an unmodified species row or this root is unknown.
                base=mon.base_types
                info=None if dex is None else dex.species_info(original.id)
                if base is None:
                    if info is None:raise ValueError('base-types-unavailable')
                    base=tuple(info.types)
                elif dex is not None:
                    if info is None:raise ValueError('base-types-unavailable')
                    if tuple(normalize_id(v)for v in base)!=tuple(normalize_id(v)for v in info.types):
                        raise ValueError('base-types-differ-original-species')
                base=[identity('types',value,none=True) for value in base]
                if not 1<=len(base)<=2:raise ValueError('base-type-count')
                base=base+[0]*(2-len(base))
                if mon.pre_transform is None and base!=arrays['types'][address].tolist() and not (live_types and dex is not None):
                    raise ValueError('changed-types-base-unavailable')
                arrays['base_types'][address]=base
                mood=happiness[seat][slot]
                if type(mood) is not int or not 0<=mood<=255:raise ValueError('packed-happiness')
                arrays['happiness'][address]=mood
                ids,pp,disabled,hidden=move_values(mon.moves)
                arrays['moves'][address]=ids;arrays['pp'][address]=pp;arrays['disabled'][address]=disabled
                arrays['hidden_power_type'][address],arrays['hidden_power_power'][address]=hidden
                if mon.pre_transform is not None:
                    saved=(original.attack,original.defense,original.special_attack,original.special_defense,original.speed)
                    if any(type(v) is not int or not 0<v<2**31 for v in saved):raise ValueError('transform-base-stats')
                    ids,pp,_,hidden=move_values(original.moves)
                    arrays['transformed'][0,seat]=True
                    arrays['transform_species'][0,seat]=identity('species',mon.id)
                    arrays['transform_stats'][0,seat]=saved
                    arrays['transform_moves'][0,seat]=ids;arrays['transform_pp'][0,seat]=pp
                    arrays['transform_hidden_power'][0,seat]=hidden
            last=side.last_used_move
            if arrays['transformed'][0,seat] and transform_last_moves is not None:
                # The CPU spec's slot was resolved against the original set.
                # Resolve the public move identity against the copied set now.
                name=normalize_id(transform_last_moves[seat] or '')
                canonical=lambda x:'hiddenpower' if x.startswith('hiddenpower') else x
                matches=[k for k,mid in enumerate(arrays['moves'][0,seat,active])
                    if mid and canonical(normalize_id(vocab['moves'][mid]))==canonical(name)]
                index=-1 if name=='transform' else matches[0] if len(matches)==1 else None
                if index is None:raise ValueError('PUBLIC_TRANSFORM_LAST_MOVE_UNAVAILABLE')
                move=identity('moves','transform') if index<0 else arrays['moves'][0,seat,active,index]
                arrays['last_action_kind'][0,seat]=2;arrays['last_action_index'][0,seat]=index
                arrays['last_move'][0,seat,active]=move
                if matches and normalize_id(side.pokemon[active].item or '')=='choiceband':
                    arrays['choice_move'][0,seat,active]=move
            elif last:
                if last=='move:struggle':
                    arrays['last_action_kind'][0,seat]=3
                    arrays['last_move'][0,seat,active]=identity('moves','struggle')
                elif last.startswith('move:'):
                    index=int(last.split(':')[1])
                    if not 0<=index<4 or arrays['moves'][0,seat,active,index]<=0:raise ValueError('last-move-slot')
                    arrays['last_action_kind'][0,seat]=2;arrays['last_action_index'][0,seat]=index
                    arrays['last_move'][0,seat,active]=arrays['moves'][0,seat,active,index]
                    # With unsupported item mutations refused at the public
                    # factory, a sampled birth ChoiceBand + actual last move
                    # implies its own private current lock, never a peer guess.
                    if normalize_id(side.pokemon[active].item or '')=='choiceband':
                        arrays['choice_move'][0,seat,active]=arrays['last_move'][0,seat,active]
                elif last.startswith('switch:'):
                    arrays['last_action_kind'][0,seat]=1;arrays['last_action_index'][0,seat]=active
                else:raise ValueError('last-action')
            if held_volatiles and 'encore' in side.volatile_statuses:
                # The lock the CPU materializer resolved is the side's last move (Showdown's effectState.move); the count
                # here is a placeholder the protocol world replaces with its draw.
                if arrays['last_action_kind'][0,seat]!=2:raise ValueError('encore-lock-unavailable')
                arrays['encore_move'][0,seat,active]=arrays['last_move'][0,seat,active];arrays['encore_counter'][0,seat,active]=1
        weather={'none':0,'rain':1,'sun':2,'sand':3,'hail':4}
        if spec.weather not in weather:raise ValueError('weather')
        arrays['weather'][0]=weather[spec.weather]
        if spec.weather!='none':
            if type(spec.weather_turns_remaining) is not int or not -1<=spec.weather_turns_remaining<=5:raise ValueError('weather-clock')
            arrays['weather_counter'][0]=max(0,spec.weather_turns_remaining)
        arrays['turn'][0]=turn-1;arrays['done'][0]=False;arrays['winner'][0]=-1
        arrays['party_order'][0]=party_orders.require_host(party_order,cursors or arrays['active'][0],arrays['species'][0])
        attract_world_source.bind_arrays(arrays)
    except (ValueError,KeyError,IndexError) as error:return Mapping(None,(str(error),))
    if host:return Mapping(BattleState(**arrays),())
    return Mapping(type(state)(**{name:j.asarray(value) for name,value in arrays.items()}),())
