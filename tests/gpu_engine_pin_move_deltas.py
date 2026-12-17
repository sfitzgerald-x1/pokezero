"""Declared source deltas of the engine mechanics pin move (git only; no engine import).

Older tests bind whole engine files to a reviewed historical commit. The pin move changes some of those files on
purpose. Each such test keeps its historical commit as the anchor and compares the current bytes with the anchor's
bytes plus exactly the replacements declared here, each found the declared number of times. Any other byte change
still fails. Every declared replacement names why it exists.
"""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]

_EXACT_DECODED = b"""def _exact_decoded(value,expected):
    \"\"\"Decoded JSON equal to expected with exact keys, lengths and primitive types (bool is not int, 1.0 is not 1).\"\"\"
    if type(value)is not type(expected):return False
    if type(expected)is dict:return value.keys()==expected.keys() and all(_exact_decoded(value[k],expected[k])for k in expected)
    if type(expected)is list:return len(value)==len(expected) and all(_exact_decoded(a,b)for a,b in zip(value,expected))
    return value==expected

"""

_PRESSURE_RULE_HOLDER = b"""def _immutable(value):
    from .public_moves import PressureLedgerRule, is_pressure_rule
    if type(value) is PressureLedgerRule:
        # The move ledger's static simulator revision (MoveTables, and so ContextTables): one exact registered str;
        # a forged or look-alike record refuses.
        return is_pressure_rule(value)
"""

# path -> ((before, after, count), ...), applied in order to the anchor's bytes.
DECLARED = {
    'gpu_engine/engine_status_residual_callbacks.py': (
        # Upstream rename Battle.faintMessages -> resolveFaints, and the residual queue's source hashes at the target.
        (b'faintMessages:Battle.prototype.faintMessages', b'resolveFaints:Battle.prototype.resolveFaints', 1),
        (b"fieldEvent='5ada727300458c9350861313d56328944a13360b80efba54eca9bcdee979a879'",
         b"fieldEvent='831eda2173d74fdcd1fce4e5a17febf9436ce265fe224b7b91ad084289f390ba'", 1),
        (b"runAction='6c36c083886cd9f924699a934ba43e3aee101c4c435fdb00a811b476bc9f23df'",
         b"runAction='faeea4f18454d5f11a179d6e561955aa99851cff2b13357dfb1f293b7b701b3a'", 1),
        (b"spreadDamage='aeefec5d8ad3851ec46a5d1bf73bfffcd74924aa36eda154873de9129a29a7bb'",
         b"spreadDamage='09a8b470f2e4ddee59f59391f1f2370b7a61b3fc151c80bf1c8fa9d724e54062'", 1),
        (b"faintMessages='62f5ba2782de2f0716c5071a3555ac238a430105b1e2e04e8b96b9cb6c9e5c4b'",
         b"resolveFaints='0b91de41a53324b21267f40a9f31d29dfea1e6410cbccb704ce62b9cbad18255'", 1),
        # The reader refuses an origin whose revision is not the engine's, by name, before running its checkout.
        (b'origin=source._rules_origin(source_rules)\n',
         b'origin=source.require_engine_origin(source._rules_origin(source_rules))\n', 1),
        # The decoded source descriptor is compared with exact types, never by plain equality.
        (b'if source_descriptor!=SINGLETON_SOURCE:', b'if not _exact_decoded(source_descriptor,SINGLETON_SOURCE):', 1),
        (b'# Positive source capability only for the absence of a status-handler tie.\n',
         _EXACT_DECODED + b'# Positive source capability only for the absence of a status-handler tie.\n', 1),
        # A decoded mapping's keys are exact str before any comparison: a str subclass key otherwise compares and hashes
        # like the expected key, and the value is then read through it.
        (b'    if type(expected)is dict:return value.keys()==expected.keys() and '
         b'all(_exact_decoded(value[k],expected[k])for k in expected)\n',
         b'    if type(expected)is dict:return len(value)==len(expected) and '
         b'all(type(k)is str for k in dict.keys(value)) and value.keys()==expected.keys() and '
         b'all(_exact_decoded(dict.__getitem__(value,k),expected[k])for k in expected)\n', 1),
    ),
    'gpu_engine/benchmark_capture_gap_census.py': (
        # The census's requested seats come from the request law (gpu_engine.request_law.seat_requests) on a host view of
        # the engine state, which sees a suspended replacement through queued_switch_target when the state carries it.
        (b'from dataclasses import dataclass\nimport time\n',
         b'from dataclasses import dataclass\nfrom types import SimpleNamespace\nimport time\n', 1),
        (b'    def requested(self):\n        state=self.engine;rows=np.arange(len(state.done))[:,None];sides=np.arange(2)[None,:]\n        hp=np.asarray(state.hp)[rows,sides,np.asarray(state.active)]\n        forced=np.asarray(state.forced_switch)|(hp<=0)\n        return ~forced.any(axis=1)[:,None]|forced\n',
         b"    def requested(self):\n        from .request_law import seat_requests\n        state=self.engine;rows=np.arange(len(state.done))[:,None];sides=np.arange(2)[None,:]\n        hp=np.asarray(state.hp)[rows,sides,np.asarray(state.active)]\n        host=SimpleNamespace(forced_switch=np.asarray(state.forced_switch),\n            **({} if getattr(state,'queued_switch_target',None) is None else dict(queued_switch_target=np.asarray(state.queued_switch_target))))\n        return seat_requests(host,hp=hp,xp=np).requested\n", 1),
    ),
    'gpu_engine/engine_lifecycle_event_device.py': (
        # The device's immutable-table holder check admits the move ledger's registered simulator-revision rule
        # (an exact registered record, validated by public_moves), so revision-bound move tables pass it.
        (b'def _immutable(value):\n', _PRESSURE_RULE_HOLDER, 1),
        # The holder comment names the replayed world's compiled rules, which the move ledger and the sleep fold
        # now share (SleepTables.rules); the check itself is unchanged.
        (b"        # The move ledger's static simulator revision (MoveTables, and so ContextTables): one exact registered str;\n        # a forged or look-alike record refuses.\n",
         b"        # The replayed world's compiled rules, held by the move ledger (MoveTables) and the sleep fold (SleepTables),\n        # and so ContextTables: exactly one of the registry's interned records; a forged or look-alike record refuses.\n", 1),
        # Gen 3 batch A3 (Trace public writer): the lifecycle Trace copy ids cover every Gen 3 ability with a public id
        # (engine_trace_callbacks.GEN3_TRACE_NAMES, data/abilities.ts nums 1-76; data/mods/gen3/abilities.ts:232-243),
        # not only the five measured copies. Same line count.
        (b"    # Closed source-specific copy vocabulary, indexed in the ORIGINAL engine\n"
         b"    # ability namespace. Never infer support from arbitrary copied IDs.\n",
         b"    # Gen 3 batch A3: every Gen 3 ability (engine_trace_callbacks.GEN3_TRACE_NAMES), indexed in the ORIGINAL engine\n"
         b"    # ability namespace; a row with no public id stays 0 (unsupported). Never infer support from other copied IDs.\n", 1),
        (b"        if weather_catalog is not None and normalize_id(n) in ('sturdy','naturalcure','oblivious','levitate','pressure') else 0\n",
         b"        if weather_catalog is not None and normalize_id(n) in trace_callbacks.GEN3_TRACE_NAMES else 0\n", 1),
        # Gen 3 batch R4 amend 2 (a stat berry eaten at +6): the pinch semantic BOOST carries the owned receipt's
        # new-old (1 below the cap, 0 at it; sim/battle.ts:2067,2111-2114), not a constant 1. Two comment lines added.
        (b"        pinch_payload=jnp.stack((actor_enc,raw[:,6],jnp.ones_like(z),jnp.full_like(z,public_mon_state.DELTA),z,z,z,z),axis=1)\n",
         b"        # Owned receipts carry new==old+1 below the cap and new==old==6 at it (engine_pinch_item_callbacks.owned): the\n"
         b"        # delta is 1 or 0, the simulator's '-boost|<mon>|<stat>|0' at +6 (sim/battle.ts:2067,2111-2114).\n"
         b"        pinch_payload=jnp.stack((actor_enc,raw[:,6],raw[:,8]-raw[:,7],jnp.full_like(z,public_mon_state.DELTA),z,z,z,z),axis=1)\n", 1),
    ),
    'gpu_engine/engine_full_v4_event_device.py': (
        # Gen 3 batch A3 (Trace public writer): the FULL writer compiles one Trace copy schema per Gen 3 ability with a
        # public id, with the display names of engine_trace_callbacks.GEN3_TRACE_NAMES (sim/pokemon.ts:1957 prints
        # ability.name), not only the five measured copies. A mapped row whose schema fails still raises. Same line count.
        (b"    trace_names={'sturdy':'Sturdy','naturalcure':'Natural Cure','oblivious':'Oblivious',\n"
         b"        'levitate':'Levitate','pressure':'Pressure'}\n",
         b"    # Gen 3 batch A3: every Gen 3 ability and its display name (engine_trace_callbacks.GEN3_TRACE_NAMES).\n"
         b"    trace_names=trace_callbacks.GEN3_TRACE_NAMES\n", 1),
        # Gen 3 batch R4, composed: 51e6873744 (Apicot data/items.ts:276-278 spd, Ganlon data/items.ts:2412-2414 def take
        # the Liechi/Petaya/Salac +1 pair) and amend 2 (a stat berry eaten at +6): one two-column row per pinch item,
        # column 0 the +1 pair, column 1 the +6 cap pair '-boost|<mon>|<stat>|0' without [from]
        # (sim/battle.ts:2067,2111-2114). Eight lines added.
        (b'    pinch_items=np.zeros(len(metadata["vocabulary"]["items"]),np.int32)\n'
         b'    for i,item in enumerate(metadata["vocabulary"]["items"]):\n'
         b'        if item in {"liechiberry":"atk","petayaberry":"spa","salacberry":"spe"}:\n'
         b'            stat={"liechiberry":"atk","petayaberry":"spa","salacberry":"spe"}[item]\n'
         b'            name={"liechiberry":"Liechi Berry","petayaberry":"Petaya Berry","salacberry":"Salac Berry"}[item]\n'
         b'            pinch_items[i]=add((f"|-enditem|{ident[0]}|{name}|[eat]",f"|-boost|{ident[0]}|{stat}|1|[from] item: {name}"),inputs.Kind.BOOST)\n',
         b'    # Column 0: the successful +1 pair; column 1: the +6 cap pair.\n'
         b'    pinch_items=np.zeros((len(metadata["vocabulary"]["items"]),2),np.int32)\n'
         b'    # Gen 3 batch R4 amend: Apicot (data/items.ts:276-278 boost spd 1) and Ganlon (data/items.ts:2412-2414 boost def 1)\n'
         b"    # take the same successful +1 pair as Liechi/Petaya/Salac (eatItem's -enditem, sim/pokemon.ts:1806, then the Item\n"
         b'    # boost line, sim/battle.ts:2099-2100). At the +6 cap the simulator still eats the berry (no boost precondition in\n'
         b'    # eatItem, sim/pokemon.ts:1802-1808) and boost() caps the request to 0 (sim/battle.ts:2067; sim/pokemon.ts:1231-1240),\n'
         b'    # so the Item effect takes the zero branch: -boost|<mon>|<stat>|0 without [from] (sim/battle.ts:2111-2114).\n'
         b'    for i,item in enumerate(metadata["vocabulary"]["items"]):\n'
         b'        if item in {"liechiberry":"atk","petayaberry":"spa","salacberry":"spe","apicotberry":"spd","ganlonberry":"def"}:\n'
         b'            stat={"liechiberry":"atk","petayaberry":"spa","salacberry":"spe","apicotberry":"spd","ganlonberry":"def"}[item]\n'
         b'            name={"liechiberry":"Liechi Berry","petayaberry":"Petaya Berry","salacberry":"Salac Berry",\n'
         b'                "apicotberry":"Apicot Berry","ganlonberry":"Ganlon Berry"}[item]\n'
         b'            pinch_items[i,0]=add((f"|-enditem|{ident[0]}|{name}|[eat]",f"|-boost|{ident[0]}|{stat}|1|[from] item: {name}"),inputs.Kind.BOOST)\n'
         b'            pinch_items[i,1]=add((f"|-enditem|{ident[0]}|{name}|[eat]",f"|-boost|{ident[0]}|{stat}|0"),inputs.Kind.BOOST)\n', 1),
        # Gen 3 batch R4 amend 2: the table's shape validation requires the two columns. Same line count.
        (b'    if tables.pinch_items.ndim!=1 or not len(tables.pinch_items):raise ValueError("original pinch item namespace required")\n',
         b'    if tables.pinch_items.ndim!=2 or not len(tables.pinch_items) or tables.pinch_items.shape[1]!=2:raise ValueError("original pinch item namespace required")\n', 1),
        # Gen 3 batch R4 amend 2: an owned receipt with new==old (the +6 cap write) selects column 1, the zero-boost
        # schema. Two lines added.
        (b'        key=jnp.where(pinch,tables.pinch_items[jnp.clip(tape.words[:,index,5],0,len(tables.pinch_items)-1)],key)\n',
         b'        # An owned receipt with new==old is the +6 cap write (engine_pinch_item_callbacks.owned): its zero-boost schema.\n'
         b'        key=jnp.where(pinch,tables.pinch_items[jnp.clip(tape.words[:,index,5],0,len(tables.pinch_items)-1),\n'
         b'            (tape.words[:,index,8]==tape.words[:,index,7]).astype(jnp.int32)],key)\n', 1),
    ),
    'gpu_engine/public_sleep.py': (
        # Part-2 (217e75def) sleep-refund delta over 0c8cc9fa/b8092a85: compiled-rules binding, departure refund
        # (_refund_skipped_on_departure), April arrival branch, and invalid-op restoration against original.
        (b'from pokezero.belief import _called_move_source\nfrom .private_team import vocabulary_binding\n',
         b'from pokezero.belief import _called_move_source\nfrom . import public_moves, replay_rules_device\nfrom .private_team import vocabulary_binding\n', 1),
        (b"COLUMNS=tuple(reference.v4_numeric_index(getattr(reference,'NUMERIC_'+n)) for n in CORE)\n\n\n"
         b"class SleepTables(NamedTuple):\n",
         b"COLUMNS=tuple(reference.v4_numeric_index(getattr(reference,'NUMERIC_'+n)) for n in CORE)\n\n\n"
         b"def sleep_rules(simulator_revision):\n"
         b"    \"\"\"The sleep tables' rules: the replay-rule registry's compiled record (replay_rules_device.CompiledRules, a static\n"
         b"    node with no leaves) for an exact str naming one registered simulator revision. It is the same interned record the\n"
         b"    move ledger holds for that revision (public_moves.ledger_rules), so the catalog's admission can require one record\n"
         b"    for both (v4_encoder.catalog_rules).\"\"\"\n"
         b"    return public_moves.ledger_rules(simulator_revision)\n\n\n"
         b"def _rules(value):\n"
         b"    try:\n"
         b"        return replay_rules_device.require_compiled(value)\n"
         b"    except replay_rules_device.ReplayRuleError:\n"
         b"        raise ValueError('sleep tables require the registry\\'s compiled rules for the world simulator revision') from None\n\n\n"
         b"def refund_at_departure(tables):\n"
         b"    \"\"\"The fold's sleep-refund rule (True: at the sleeper's departure, 24c80eef; False: at its next arrival,\n"
         b"    f76228a1): the compiled registry record's sleep_skipped_time_refund, bound in tables.rules.\"\"\"\n"
         b"    return _rules(tables.rules).sleep_skipped_time_refund=='refund_at_switch_out'\n\n\n"
         b"def is_refund_rule(value):\n"
         b"    \"\"\"For immutable-holder checks: True only for exactly one of the registry's compiled records.\"\"\"\n"
         b"    try:_rules(value)\n"
         b"    except ValueError:return False\n"
         b"    return True\n\n\n"
         b"class SleepTables(NamedTuple):\n", 1),
        (b'    binding: jax.Array\n    species_count: jax.Array\n\n\ndef compile_sleep(species_catalog,vocabulary):\n',
         b'    binding: jax.Array\n    species_count: jax.Array\n'
         b"    # The replayed world's rules (sleep_rules): a static node, not a leaf, and outside `binding`.\n"
         b'    rules: object\n\n\n'
         b'def compile_sleep(species_catalog,vocabulary,*,simulator_revision):\n'
         b'    # simulator_revision: the revision of the world the fold replays (as public_moves.compile_moves).\n'
         b'    rules=sleep_rules(simulator_revision)\n', 1),
        (b"    return SleepTables(species_catalog.device.binding,vb,jnp.asarray(np.frombuffer(digest,dtype='>u4').astype(np.uint32)),\n"
         b"        jnp.asarray(len(species_catalog.names),jnp.int32))\n",
         b"    return SleepTables(species_catalog.device.binding,vb,jnp.asarray(np.frombuffer(digest,dtype='>u4').astype(np.uint32)),\n"
         b"        jnp.asarray(len(species_catalog.names),jnp.int32),rules)\n", 1),
        (b'def apply(state,tables,mons,*,operation,side=-1,slot=-1,encounter=0,first=0,second=0,\n',
         b'def _refund_skipped_on_departure(state,leaving,old_address):\n'
         b'    """24c80eef slp.onSwitchOut: a living sleeper\'s trailing Sleep Talk/Snore attempts go back to its\n'
         b'    timer as it departs, one unit each (the count is of attempts, so one per skipped attempt, Early\n'
         b'    Bird included). A pending cant saw no sleepUsable move, so the simulator already cleared its run:\n'
         b'    refund nothing and leave the stale count to UPKEEP, as an arrival does."""\n'
         b'    refund=leaving&(state.status[old_address]==SLEEP)&~state.pending[old_address]&(state.skipped[old_address]>0)\n'
         b'    return state._replace(count=state.count.at[old_address].set(jnp.where(refund,\n'
         b'            jnp.maximum(0,state.count[old_address]-state.skipped[old_address]),state.count[old_address])),\n'
         b'        skipped=state.skipped.at[old_address].set(jnp.where(refund,0,state.skipped[old_address])))\n\n\n'
         b'def apply(state,tables,mons,*,operation,side=-1,slot=-1,encounter=0,first=0,second=0,\n', 1),
        (b'    out=state._asdict();put=lambda arr,val:arr.at[address].set(val)\n'
         b'    # The outgoing explicit status is saved before the incoming stint resets.\n'
         b'    old_slot=jnp.clip(state.active[row,seat],0,5);old_address=(row,seat,old_slot)\n'
         b'    leaving=arrive&state.live[row,seat]&~state.literal_faint[old_address]\n',
         b'    # The outgoing explicit status is saved before the incoming stint resets.\n'
         b'    old_slot=jnp.clip(state.active[row,seat],0,5);old_address=(row,seat,old_slot)\n'
         b'    leaving=arrive&state.live[row,seat]&~state.literal_faint[old_address]\n'
         b'    original=state;departure_refund=refund_at_departure(tables)\n'
         b'    if departure_refund:state=_refund_skipped_on_departure(state,leaving,old_address)\n'
         b'    out=state._asdict();put=lambda arr,val:arr.at[address].set(val)\n', 1),
        (b'    count=jnp.where(arrive&(incoming==SLEEP),jnp.maximum(0,state.count[address]-state.skipped[address]),state.count[address])\n',
         b"    # f76228a1 slp.onSwitchIn: the arriving sleeper's stored run goes back to its timer now.\n"
         b'    count=state.count[address] if departure_refund else jnp.where(arrive&(incoming==SLEEP),\n'
         b'        jnp.maximum(0,state.count[address]-state.skipped[address]),state.count[address])\n', 1),
        (b'    output=jax.tree.map(lambda new,old:jnp.where(use.reshape((b,)+(1,)*(old.ndim-1)),new,old),output,state)\n',
         b'    output=jax.tree.map(lambda new,old:jnp.where(use.reshape((b,)+(1,)*(old.ndim-1)),new,old),output,original)\n', 1),
    ),
}


# 'path::function' -> ((before, after, count), ...), applied in order to ast.unparse of the anchor's function. For AST
# pins that compare one function's unparsed source rather than whole-file bytes.
DECLARED_SOURCE = {
    'src/pokezero/v5_worker.py::_prepare_runtime': (
        # Mechanics guard (75c93ea4c): refuse regression-fixture worlds and undeclared/mismatched runtime mechanics before
        # any compilation imports or reads.
        ('    from .category_vocab import CategoryVocabulary\n',
         "    from gpu_engine.mechanics_guard import refuse_regression_fixture_world, require_metadata_engine_mechanics\n"
         "    refuse_regression_fixture_world(runtime, vocabulary, context='v5_worker._prepare_runtime')\n"
         "    require_metadata_engine_mechanics(runtime, context='v5_worker._prepare_runtime')\n"
         '    from .category_vocab import CategoryVocabulary\n', 1),
        # The public PP ledger is bound to the replayed world's simulator revision: the worker names the engine's
        # mechanics revision when it compiles the encoder catalog.
        ('    catalog = v4_encoder.compile_encoder(public_belief.compile_source(belief), dex, vocabulary, checkpoint_sha256=',
         '    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION\n'
         '    catalog = v4_encoder.compile_encoder(public_belief.compile_source(belief), dex, vocabulary, '
         'simulator_revision=ENGINE_MECHANICS_REVISION, checkpoint_sha256=', 1),
        # Mechanics guard (75c93ea4c): verify the Showdown checkout matches the contract's simulator revision before returning.
        ('    return (prepared, pool, public, contract)',
         "    from .live_protocol_actor import require_contract_simulator_revision\n"
         "    require_contract_simulator_revision(contract, showdown_root=show['root'], context='v5_worker._prepare_runtime')\n"
         '    return (prepared, pool, public, contract)', 1),
    ),
}


def apply_declared_source(key, unparsed):
    """ast.unparse of the anchor's function plus exactly the declared replacements for key."""
    expected = unparsed
    for before, after, count in DECLARED_SOURCE[key]:
        found = expected.count(before)
        if found != count:
            raise AssertionError(f'{key}: declared text found {found} times, expected {count}: {before[:80]!r}')
        expected = expected.replace(before, after)
    return expected


def show(rev, path):
    return subprocess.check_output(['git', 'show', f'{rev}:{path}'], cwd=ROOT)


def apply_declared(path, anchor_bytes):
    """The anchor's bytes plus exactly the declared replacements for path (each found the declared number of times)."""
    expected = anchor_bytes
    for before, after, count in DECLARED[path]:
        found = expected.count(before)
        if found != count:
            raise AssertionError(f'{path}: declared text found {found} times, expected {count}: {before[:80]!r}')
        expected = expected.replace(before, after)
    return expected


def anchored(rev, path):
    """Bytes a byte pin on path at rev expects now: the anchor's bytes, plus the declared deltas if path has any."""
    original = show(rev, path)
    return apply_declared(path, original) if path in DECLARED else original
