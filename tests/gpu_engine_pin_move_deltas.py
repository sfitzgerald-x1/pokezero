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
