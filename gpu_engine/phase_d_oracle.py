"""Request-local Showdown oracle rules for the live depth-two measurement.

M keeps compatible initial samples. A missing switch target conditions the
independent hidden-species draw on membership. For moves, rejection sampling
tries up to 32 starts per world and checks the materialized legal action. Each
world must also have one matching priced encoder lane, or the decision refuses.
Pass requires a waiting peer in every world.

T reconstructs one ordered team from the peer's current private request.
All worlds materialize that start with their original, distinct kernel seeds.
The owning wire, persistent encoder session and below-root policy stay unchanged.

L, X and D condition the worlds on the committed action exactly as M does (the
constructor's DrawCondition path: an oracle with an action and no team), and
differ only in the root opponent prior (root_operator):
- L (leak only): the configured reply model's prior (br_fp's, or the evaluator's
  own under O), unchanged;
- X: lambda * onehot(committed action) + (1 - lambda) * the configured model's
  softmax over the world's legal replies (mixture); lambda 0 is L and lambda 1 is
  M exactly (the same code path, so the same decision and q values);
- P: the request's distribution without any committed action; worlds are not conditioned.
- D: the request's distribution over FP's actions (each an action identity with a
  weight), mapped to each world's priced legal lanes by identity and renormalized
  over them (distribution); the committed action is rechecked as M's.
A restricted prior is carried as a WorldPrices whose legal mask is its support and
whose logits are the log-probabilities there, so averaging's softmax over the
legal replies is that prior. The oracle prices the root opponent decision only:
below the root the request's reply scope applies (depthn_live_search).
"""
from dataclasses import dataclass, replace
import math
import re


STATS = ('atk', 'def', 'spa', 'spd', 'spe')
STATUS = {'': 0, 'par': 1, 'brn': 2, 'psn': 3, 'tox': 4, 'slp': 5, 'frz': 6}
MAX_MOVE_DRAWS = 32


def condition(mon):
    value = mon.get('condition')
    if value == '0 fnt':
        return 0, None, ''
    match = re.fullmatch(r'(\d+)/(\d+)(?: (par|brn|psn|tox|slp|frz))?', value) if isinstance(value, str) else None
    if match:
        hp, maximum = map(int, match.groups()[:2])
        if 0 < hp <= maximum:
            return hp, maximum, match[3] or ''
    raise ValueError('oracle team requires exact Showdown HP and status')


def species(mon):
    return mon['details'].split(',', 1)[0].strip()


def validate(value, owner):
    """Use the client's wire schema at the server boundary, then check the constructor's literal facts."""
    from pokezero import foulplay_oracle
    if owner not in ('p1', 'p2') or type(value) is not dict or type(value.get('mode')) is not str:
        raise ValueError('oracle mode and owning seat required')
    foulplay_oracle.validate(value, value['mode'], 'p2' if owner == 'p1' else 'p1')
    if 'team' not in value:
        return
    from pokezero.dex import normalize_id
    team = value['team']
    for mon in team:
        if not species(mon) or any(c in mon['details'] for c in '|]\n\r') or not (mon.get('baseAbility') or mon.get('ability')):
            raise ValueError('oracle team requires literal species details and ability')
        condition(mon)
    if len({m['ident'] for m in team}) != 6 or len({normalize_id(species(m)) for m in team}) != 6 or not team[0]['active'] or any(m['active'] for m in team[1:]):
        raise ValueError('oracle team requires six distinct members in singles request order')
    if value.get('action', {}).get('kind') == 'switch':
        switch_species(value['action'], team)


def starting_team(team, switches):
    """Undo Showdown's active-to-position-zero swaps before the constructor replays them."""
    from pokezero.dex import normalize_id
    rows = list(team)
    names = [normalize_id(species(m)) for m in rows]
    if not switches or switches[-1] != names[0]:
        raise ValueError('ORACLE_TEAM_ACTIVE_MISMATCH')
    for previous in reversed(switches[:-1]):
        if previous not in names:
            raise ValueError('ORACLE_TEAM_SWITCH_HISTORY_MISMATCH')
        i = names.index(previous)
        names[0], names[i] = names[i], names[0]
        rows[0], rows[i] = rows[i], rows[0]
    return rows


def true_start(root, team, switches, source, owner, lines):
    """Use the truth ladder's own/peer fixture reconstruction and original private move order."""
    from pokezero import determinization as det
    from pokezero.dex import normalize_id
    from pokezero.env import BattleStartOverride
    from pokezero.showdown_fixture import pack_team
    from .phase_d_live_worlds import _own_happiness
    ctx = root.context
    ours, reason = det._self_team_from_metadata_result(det._root_self_team_payload(ctx, team_size=6)
        or ctx.observation.metadata.get('self_team'), team_size=6, set_source=source)
    if ours is None:
        raise ValueError(f'ORACLE_OWN_TEAM_UNAVAILABLE: {reason}')
    # Initial items determine the randbat spread. Public consumption/Knock Off is
    # applied by the normal mapper. Unreconstructable item changes refuse there.
    removed = {}
    for line in lines:
        parts = line.split('|')
        if len(parts) >= 4 and parts[1] == '-enditem' and parts[2].startswith(f'p{2-owner}a: '):
            removed.setdefault(parts[2].replace('a: ', ': ', 1), normalize_id(parts[3]))
    rows = starting_team(team, switches)
    fixtures = []
    for mon in rows:
        _, maximum, _ = condition(mon)
        stats = dict(mon['stats'])
        if maximum is not None:
            stats['hp'] = maximum
        fixtures.append(dict(species=species(mon), details=mon['details'], moves=mon['moves'],
            ability=mon.get('baseAbility') or mon['ability'], item=mon['item'] or removed.get(mon['ident']), stats=stats))
    theirs, reason = det._self_team_from_metadata_result(fixtures, team_size=6, set_source=source)
    if theirs is None:
        raise ValueError(f'ORACLE_PEER_TEAM_UNAVAILABLE: {reason}')
    packed = pack_team(theirs).split(']')
    for i, mon in enumerate(rows):
        happiness = _own_happiness(mon, mon['moves'], normalize_id(species(mon)))
        if happiness is not None and happiness != 255:
            fields = packed[i].split('|')
            fields[11] = str(happiness)
            packed[i] = '|'.join(fields)
    return BattleStartOverride(player_teams={f'p{owner+1}': pack_team(ours), f'p{2-owner}': ']'.join(packed)},
        observation_format_id=ctx.format_id)


def switch_species(action, team=None):
    """The literal forme from the selected private slot. MT independently supplies that slot."""
    from pokezero.dex import normalize_id
    target = action.get('species')
    if not isinstance(target, str) or not target or target != normalize_id(target):
        raise ValueError('ORACLE_SWITCH_SPECIES_REQUIRED')
    if team is not None:
        matches = [mon for mon in team if mon['ident'] == action['id']]
        if (len(matches) != 1 or normalize_id(species(matches[0])) != target
                or matches[0]['active'] or condition(matches[0])[0] == 0):
            raise ValueError('ORACLE_SWITCH_ROSTER_MISMATCH')
    return target


@dataclass(frozen=True)
class DrawCondition:
    peer: str
    action: dict
    active_species: str | None = None

    @property
    def required_species(self):
        return self.action.get('species')

    def accepts(self, start):
        """Cheap membership prefilter. Synthetic, copied and charged moves need the physical state."""
        from pokezero.dex import normalize_id
        from pokezero.randbat import canonical_gen3_randbat_species_id
        from pokezero.engine_world import unpack_team, hidden_power_engine_id
        from .phase_d_constructor_rules import _move_key
        if self.required_species is None and self.active_species is None:
            return True
        members = unpack_team(start.player_teams[self.peer])
        if self.required_species is not None:
            return any(normalize_id(mon.species) == self.required_species for mon in members)
        for mon in members:
            if canonical_gen3_randbat_species_id(mon.species) != canonical_gen3_randbat_species_id(self.active_species):
                continue
            if not any(_move_key(move) == self.action['id'] for move in mon.moves):
                continue
            if self.action['id'] == 'hiddenpower' and ('type' in self.action or 'power' in self.action):
                # The packed IVs are already available. Avoid materializing a base set with the wrong Hidden Power.
                resolved = hidden_power_engine_id('hiddenpower', mon.ivs)
                if not hp_matches(self.action, resolved[len('hiddenpower'):-2], int(resolved[-2:])):
                    continue
            return True
        return False


def draw_condition(action, root, lines, owner):
    peer = f'p{2-owner}'
    if action['kind'] != 'move' or action['id'] in ('struggle', 'recharge'):
        return DrawCondition(peer, action)
    from .phase_d_transform import history
    from pokezero.engine_world import _CHARGE_VOLATILES
    side = root.materialization_payload['sides'][peer]
    if peer in history(lines)['copies'] or any(v in _CHARGE_VOLATILES for v in side.get('volatiles', ())):
        return DrawCondition(peer, action)
    active = [row for row in side['pokemon'] if row.get('active')]
    if len(active) != 1:
        raise ValueError('ORACLE_PEER_ACTIVE_UNAVAILABLE')
    return DrawCondition(peer, action, active[0]['species'])


LEGAL_INFEASIBLE = 'ORACLE_ACTION_LEGALLY_INFEASIBLE'


def condition_draw(draw, condition, materialize, *, fixed_team=False):
    """Bounded proposals per global world. Retry only membership and confirmed action mismatches."""
    target = condition.required_species
    limit = 2 if target is not None else MAX_MOVE_DRAWS
    if fixed_team:
        limit = 1
    check = dict(kind='ORACLE_ACTION_CONDITION', attempts=0, first_match=False, accepted=False, legal_rejections=0)
    last = 'no matching member or move in the sampled team'
    for attempt in range(1, limit + 1):
        check['attempts'] = attempt
        start, reason = draw(target if attempt > 1 else None)
        if start is None:
            return None, reason or 'public-sampler-unavailable', check
        if not condition.accepts(start):
            continue
        made = materialize(start)
        if made.state is not None:
            check.update(first_match=attempt == 1, accepted=True)
            return made, None, check
        if not made.refusals or not made.refusals[0].startswith(LEGAL_INFEASIBLE + ':'):
            return made, None, check
        last = made.refusals[0]
        check['legal_rejections'] += 1
    return None, f'ORACLE_ACTION_DRAW_EXHAUSTED: {condition.action} after {limit} draws ({last})', check


def hp_matches(action, kind, power):
    return ('type' not in action or action['type'] == kind) and ('power' not in action or action['power'] == power)


def _labels(action, state, foe, vocabulary, bench, *, struggling):
    """Action identities in the supplied bench order, with charge/recharge collapsed to encoder lane zero."""
    from pokezero.dex import normalize_id
    from .phase_d_constructor_rules import _move_key
    labels = [None] * 9
    active = int(state.active[0, foe])
    if action['kind'] == 'switch':
        if sorted(bench) != [slot for slot in range(6) if slot != active]:
            raise ValueError('ORACLE_SWITCH_ORDER_INVALID')
        for lane, slot in enumerate(bench, start=4):
            name = vocabulary['species'][int(state.species[0, foe, slot])]
            if normalize_id(name) == action['species']:
                labels[lane] = action['id']
        return labels
    at = (0, foe, active)
    if int(state.recharge_counter[at]) > 0:
        labels[0] = 'recharge'
        return labels
    charge = int(state.charge_move[at])
    if charge:
        moves = (charge,)
    elif struggling:
        labels[0] = 'struggle'
        return labels
    else:
        moves = state.moves[at]
    for slot, move in enumerate(moves):
        if not int(move):
            continue
        name = _move_key(vocabulary['moves'][int(move)])
        if name != action['id']:
            continue
        if name == 'hiddenpower' and ('type' in action or 'power' in action):
            hp_type = normalize_id(vocabulary['types'][int(state.hidden_power_type[at])])
            if not hp_matches(action, hp_type, int(state.hidden_power_power[at])):
                continue
        labels[slot] = name
    return labels


def check_materialized(action, state, foe, vocabulary, mask, struggling):
    """Check the same identities against the requested physical lanes before pricing and peer reordering."""
    legal = tuple(map(bool, mask))
    if action['kind'] == 'pass':
        if any(legal):
            raise ValueError(f'{LEGAL_INFEASIBLE}: pass on requested peer')
        return
    active = int(state.active[0, foe])
    bench = [slot for slot in range(6) if slot != active]
    labels = _labels(action, state, foe, vocabulary, bench, struggling=struggling)
    charge = int(state.charge_move[0, foe, active])
    if charge:
        # The encoder puts the physical charge slot in lane 0. Baton Pass can leave no matching slot.
        charge_slot = next((i for i, move in enumerate(state.moves[0, foe, active]) if int(move) == charge), 0)
        legal = (legal[charge_slot], False, False, False, *legal[4:])
    count = sum(ok and label == action['id'] for ok, label in zip(legal, labels))
    if count != 1:
        raise ValueError(f'{LEGAL_INFEASIBLE}: {action}, {count} legal matches')


def point_mass(prices, action, labels, index):
    """One-hot root support in this world, or an explicit whole-decision refusal."""
    if prices is None:
        raise ValueError(f'ORACLE_ACTION_UNPRICED_WORLD: world {index}')
    if action['kind'] == 'pass':
        if prices.opponent_requested:
            raise ValueError(f'ORACLE_PASS_MISMATCH: world {index} requires a peer choice')
        return prices
    want = action['id']
    matches = [i for i, label in enumerate(labels) if prices.opponent_requested and prices.opponent_legal[i] and label == want]
    if len(matches) != 1:
        raise ValueError(f'ORACLE_ACTION_UNAVAILABLE: world {index}, {action}, {len(matches)} priced legal matches')
    return replace(prices, opponent_legal=tuple(i == matches[0] for i in range(9)))


def _world_labels(action, price, world, foe, vocabulary):
    """The action's identity labels over this world's encoder lanes (() for a pass or a world without a requested peer)."""
    if price is None or not price.opponent_requested or action['kind'] == 'pass':
        return ()
    state = world.state
    active = int(state.active[0, foe])
    bench = [int(p) for p in world.public.own_order[0, foe] if int(p) != active] if action['kind'] == 'switch' else ()
    struggling = False
    if (action['kind'] == 'move' and tuple(price.opponent_legal[:4]) == (True, False, False, False)
            and not int(state.charge_move[0, foe, active]) and not int(state.recharge_counter[0, foe, active])):
        from .phase_d_protocol_world import _oracle_struggling
        struggling = bool(_oracle_struggling(state)[0, foe])
    return _labels(action, state, foe, vocabulary, bench, struggling=struggling)


def _priced_worlds(blocks, worlds):
    from itertools import chain
    prices = tuple(chain.from_iterable(blocks))
    if len(prices) != len(worlds):
        raise ValueError('ORACLE_WORLD_COUNT_MISMATCH')
    for i, world in enumerate(worlds):
        if world.index != i:
            raise ValueError('ORACLE_WORLD_ORDER_MISMATCH')
    return prices


def root_replies(blocks, worlds, request, vocabulary):
    """Recheck every completed world's priced encoder lane, including the relative bench order."""
    action = request['oracle']['action']
    foe = int(request['owner'] == 'p1')
    if action['kind'] == 'switch':
        switch_species(action, request['oracle'].get('team'))
    prices = _priced_worlds(blocks, worlds)
    result = []
    for i, (price, world) in enumerate(zip(prices, worlds)):
        labels = _world_labels(action, price, world, foe, vocabulary)
        result.append(point_mass(price, action, labels, i))
    return [tuple(result[i:i+2]) for i in range(0, len(result), 2)]


def _restricted(price, probabilities):
    """A requested world's prices with the root prior `probabilities` (nine nonnegative weights summing to 1 over a
    subset of its legal replies): the legal mask becomes the support, the logits its log-probabilities (zero elsewhere)."""
    from pokezero import v5_gumbel
    support = tuple(bool(price.opponent_legal[i]) and probabilities[i] > 0 for i in range(9))
    if not any(support):
        raise ValueError('ORACLE_PRIOR_WITHOUT_SUPPORT')
    logits = tuple(math.log(probabilities[i]) if support[i] else 0. for i in range(9))
    return v5_gumbel.WorldPrices(True, support, logits, price.joint_values)


def mixture(blocks, worlds, request, vocabulary, lam):
    """X's root prior (module docstring) on the configured model's backed-up blocks: lam * onehot(committed action) +
    (1 - lam) * the model's softmax over each world's legal replies, 0 < lam < 1 (the endpoints are L and M, played on
    their own paths). The committed action is rechecked per world exactly as M's (root_replies' refusals)."""
    from pokezero import v5_gumbel
    if type(lam) not in (int, float) or isinstance(lam, bool) or not 0 < lam < 1:
        raise ValueError('ORACLE_LAMBDA_OUTSIDE_OPEN_INTERVAL')
    point = [w for pair in root_replies(blocks, worlds, request, vocabulary) for w in pair]
    model = _priced_worlds(blocks, worlds)
    out = []
    for one, price in zip(point, model):
        if not price.opponent_requested:   # a pass: point_mass checked the waiting peer; nothing to mix
            out.append(price)
            continue
        lane = one.opponent_legal.index(True)
        prior = v5_gumbel._probabilities(price.opponent_logits, price.opponent_legal)
        out.append(_restricted(price, tuple((1 - lam) * prior[i] + (lam if i == lane else 0.) for i in range(9))))
    return [tuple(out[i:i+2]) for i in range(0, len(out), 2)]


def distribution(blocks, worlds, request, vocabulary, *, support=None):
    """Map the supplied root law to priced legal lanes. D retains its conditioned-world behavior.

    P measures normalized unsupported mass BEFORE renormalization, in every world. Its optional
    unsupported_mass_limit bounds each world's loss (default zero); exceeding it refuses the whole
    request. `support` receives per-world and request-aggregate measurements even on that refusal.
    Total loss of support still refuses at a permissive limit. No world is dropped or redrawn.
    """
    oracle = request['oracle']
    foe = int(request['owner'] == 'p1')
    prices = _priced_worlds(blocks, worlds)
    point = ([w for pair in root_replies(blocks, worlds, request, vocabulary) for w in pair]
             if 'action' in oracle else prices)
    entries = oracle['distribution']
    passing = len(entries) == 1 and entries[0]['action']['kind'] == 'pass'
    for entry in entries:
        if entry['action']['kind'] == 'switch':
            switch_species(entry['action'])
    probability_only = oracle['mode'] == 'P'
    if probability_only and not prices:
        raise ValueError('ORACLE_WORLD_COUNT_MISMATCH: no priced worlds')
    source_total = math.fsum(float(entry['p']) for entry in entries) if probability_only else None
    out, losses, empty_worlds = [], [], []
    for i, (one, price, world) in enumerate(zip(point, prices, worlds)):
        if price is None:
            raise ValueError(f'ORACLE_ACTION_UNPRICED_WORLD: world {i}')
        if passing != (not price.opponent_requested):
            raise ValueError(f'ORACLE_DISTRIBUTION_PASS_MISMATCH: world {i}')
        if not price.opponent_requested:
            out.append(one)
            losses.append(0.)
            continue
        weights, missing = [0.] * 9, []
        for entry in entries:
            if probability_only and entry['p'] == 0:
                continue   # zero mass cannot make P's support ambiguous or unsupported
            action = entry['action']
            labels = _world_labels(action, price, world, foe, vocabulary)
            lanes = [k for k, label in enumerate(labels) if price.opponent_legal[k] and label == action['id']]
            if len(lanes) > 1:
                raise ValueError(f'ORACLE_DISTRIBUTION_AMBIGUOUS: world {i}, {action}, {len(lanes)} priced legal matches')
            if lanes:
                weights[lanes[0]] += float(entry['p'])
            elif probability_only:
                missing.append(float(entry['p']))
        total = math.fsum(weights)
        if probability_only:
            lost = math.fsum(missing)
            # Positive loss must not underflow to zero and evade the strict default.
            losses.append(max(math.ulp(0.), lost / source_total) if lost else 0.)
        if not total > 0:
            if not probability_only:
                raise ValueError(f'ORACLE_DISTRIBUTION_UNSUPPORTED: world {i} has no priced legal action with weight')
            empty_worlds.append(i)
            out.append(None)
        else:
            out.append(_restricted(price, tuple(w / total for w in weights)))
    if probability_only:
        limit = float(oracle.get('unsupported_mass_limit', 0.))
        from pokezero.foulplay_oracle import distribution_support
        measured = distribution_support(losses, limit, empty_worlds=empty_worlds)
        if support is not None:
            support.update(measured)
        if measured['over_limit_worlds']:
            raise ValueError(f'ORACLE_P_UNSUPPORTED_MASS: {measured["over_limit_worlds"]} worlds exceed limit {limit}; '
                             f'max {measured["max_unsupported_mass"]}')
        if empty_worlds:
            raise ValueError(f'ORACLE_DISTRIBUTION_UNSUPPORTED: world {empty_worlds[0]} has no priced legal action with weight')
    return [tuple(out[i:i+2]) for i in range(0, len(out), 2)]


def effective_mode(oracle):
    """The root operator's mode of a validated oracle: X at lambda 0 is L and at lambda 1 is M (their own paths); else the
    mode itself."""
    mode = oracle['mode']
    if mode == 'X' and oracle['lambda'] in (0, 1):
        return 'M' if oracle['lambda'] == 1 else 'L'
    return mode
