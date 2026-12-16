"""Shared test-only byte reversals for ``gpu_engine/v4_encoder.py`` across the trap and Part 1/2 layers.

Distinctly attributable to the player-view trap layer (``reverse_trap_switch_legality_bytes``) and
separately to the Part 1/2 replay-rule mechanics layer (``reverse_part1_part2_v4_encoder_bytes``).
Used before parsing for AST-anchored proofs and before raw-byte comparison for byte-anchored
siblings; never relaxes historical anchors or normalizes whitespace/AST on raw-byte checks.
"""
from __future__ import annotations

import ast

TRAP_OPTIONAL_KEYS = frozenset({'self_moves', 'set_posterior_narrowing', 'set_posterior_law', 'switch_legality'})

# Independently pinned content digests of gpu_engine/v4_encoder.py at the Guard head and at main (05c28a4e),
# so raw-byte verification never requires an unmerged intermediate commit object to exist in the clone.
GUARD_V4_ENCODER_BYTES = 41567
GUARD_V4_ENCODER_SHA256 = 'ccd75e01a2b25f0f25db0838fe50667abe2e8b127463020109bfe3cdb24414e7'
MAIN_V4_ENCODER_COMMIT = '05c28a4e3759b813202f27b9e2fd3fa6a82baef7'
MAIN_V4_ENCODER_BYTES = 38636
MAIN_V4_ENCODER_SHA256 = '9025a67d2463f61f841b249f6ffa3e4d9cd3432d4fc8028cefbc46a88d15b1bc'

# Exact 4-hunk byte delta introduced by Trap Commit 1 (696ffd178..4dd4897b3) on gpu_engine/v4_encoder.py.
TRAP_V4_ENCODER_BYTE_HUNKS: tuple[tuple[str, bytes, bytes], ...] = (
    (
        'OPTIONAL_KEYS',
        b"OPTIONAL_KEYS=frozenset({'self_moves','set_posterior_narrowing','set_posterior_law','switch_legality'})\n",
        b"OPTIONAL_KEYS=frozenset({'self_moves','set_posterior_narrowing','set_posterior_law'})\n",
    ),
    (
        'Masks.switch_legality_field',
        (
            b"    # Player-view switch legality convention: 'execution' (absent default, byte-unchanged April binding) or 'request'\n"
            b"    # (declared December contracts). OPTIONAL and NOT encode-only: present as 'request', it joins Catalog.binding.\n"
            b"    switch_legality: str = 'execution'\n"
        ),
        b'',
    ),
    (
        'Masks.from_checkpoint_validation',
        (
            b"            elif key=='switch_legality':\n"
            b"                if type(value) is not str or value not in ('execution','request'):\n"
            b"                    raise ValueError(\"switch_legality must be exact 'execution' or 'request'\")\n"
        ),
        b'',
    ),
    (
        'compile_encoder.binding_masks_pop',
        (
            b"    binding_masks={k:v for k,v in feature_masks.items() if k not in ENCODE_ONLY}\n"
            b"    if binding_masks.get('switch_legality')=='execution':binding_masks.pop('switch_legality')\n"
            b"    bindings=dict(checkpoint=checkpoint_sha256,masks=binding_masks,schema=SCHEMA,\n"
        ),
        (
            b"    bindings=dict(checkpoint=checkpoint_sha256,masks={k:v for k,v in feature_masks.items() if k not in ENCODE_ONLY},schema=SCHEMA,\n"
        ),
    ),
)

# Exact Part 1/2 byte delta between main (05c28a4e) and Guard head (696ffd178) on gpu_engine/v4_encoder.py,
# kept strictly separate from the trap layer's 4 hunks above.
PART1_PART2_V4_ENCODER_BYTE_HUNKS: tuple[tuple[str, bytes, bytes], ...] = (
    (
        'import_replay_rules_device',
        b"from . import public_belief,public_moves,public_abilities,public_items,public_team,public_field,replay_rules_device\n",
        b"from . import public_belief,public_moves,public_abilities,public_items,public_team,public_field\n",
    ),
    (
        'static_snapshot_compiled_rules',
        (
            b"    if type(value) is replay_rules_device.CompiledRules:\n"
            b"        # The move ledger's replay rules: an interned, immutable registry record (public_moves.ledger_rules).\n"
            b"        return replay_rules_device.require_compiled(value), ()\n"
        ),
        b'',
    ),
    (
        'catalog_rules_and_registration',
        (
            b"def catalog_rules(catalog):\n"
            b"    \"\"\"Authenticate a compiled catalog outside a trace and return its single interned CompiledRules.\"\"\"\n"
            b"    replay_rules_device._not_tracing()\n"
            b"    check_catalog(catalog)\n"
            b"    paths = replay_rules_device.rule_paths(Catalog)\n"
            b"    if not paths:\n"
            b"        raise replay_rules_device.ReplayRuleError('v4_encoder.Catalog has no registered rule paths')\n"
            b"    rules = replay_rules_device.require_compiled(replay_rules_device._resolve(catalog, paths[0]))\n"
            b"    replay_rules_device._require_aliases(catalog, paths, rules)\n"
            b"    if catalog.self_moves is not None:\n"
            b"        if (type(catalog.self_moves) is not private_self_moves.Catalog\n"
            b"                or catalog.self_moves.moves is not catalog.moves\n"
            b"                or catalog.self_moves.moves.device is not catalog.moves.device\n"
            b"                or catalog.self_moves.moves.device.rules is not rules):\n"
            b"            raise replay_rules_device.ReplayRuleError(\n"
            b"                'catalog alias self_moves.moves.device.rules does not hold the admitted rules')\n"
            b"    return rules\n"
            b"\n"
            b"\n"
            b"replay_rules_device._register_catalog_type(\n"
            b"    Catalog,\n"
            b"    catalog_rules,\n"
            b"    (('moves', 'device', 'rules'),\n"
            b"     ('tendency', 'moves', 'device', 'rules'),\n"
            b"     ('context', 'moves', 'rules'),\n"
            b"     ('features', 'move_tables', 'rules'),\n"
            b"     # The sleep fold's rules (public_sleep.SleepTables.rules) are the move ledger's record, read in the catalog and\n"
            b"     # in its context: one world, so the admission requires both aliases to hold the admitted rules.\n"
            b"     ('sleep', 'rules'),\n"
            b"     ('context', 'sleep', 'rules')),\n"
            b")\n"
            b"\n"
            b"\n"
            b"def compile_encoder(source,dex,vocabulary,*,simulator_revision,checkpoint_sha256,feature_masks):\n"
            b"    # simulator_revision: the effective simulator revision of the world the fold replays (a protocol stream's Showdown\n"
            b"    # checkout, or the engine's mechanics revision for an engine battle). Required, no default; the move ledger\n"
            b"    # (public_moves.compile_moves) refuses any revision the replay-rule registry does not describe.\n"
            b"    public_moves.ledger_rules(simulator_revision)\n"
        ),
        b"def compile_encoder(source,dex,vocabulary,*,checkpoint_sha256,feature_masks):\n",
    ),
    (
        'compile_moves_simulator_revision',
        b"    moves=public_moves.compile_moves(source,dex,vocabulary,simulator_revision=simulator_revision)\n",
        b"    moves=public_moves.compile_moves(source,dex,vocabulary)\n",
    ),
    (
        'compile_sleep_simulator_revision',
        b"    sleep=public_sleep.compile_sleep(species,vocabulary,simulator_revision=simulator_revision)\n",
        b"    sleep=public_sleep.compile_sleep(species,vocabulary)\n",
    ),
    (
        'compile_switch_evidence_simulator_revision',
        b"    switches=public_switch_evidence.compile_switch_evidence(source,species,abilities,simulator_revision=simulator_revision)\n",
        b"    switches=public_switch_evidence.compile_switch_evidence(source,species,abilities)\n",
    ),
    (
        'parse_own_requests_own_world',
        (
            b"    # V2 self_moves: the own-PP ledger replays the catalog's own world. Its simulator revision is the catalog's one\n"
            b"    # admitted rules record (catalog_rules: every rule alias of the authenticated catalog), and its always-Pressure\n"
            b"    # species are those of the catalog's bound set source; a supplied history must have been built with both.\n"
            b"    own_world=None\n"
            b"    if catalog.self_moves is not None and own_lines is not None:\n"
            b"        from pokezero.own_moves import pressure_species\n"
            b"        own_world=dict(simulator_revision=catalog_rules(catalog).revision,pressure_species=pressure_species(catalog.source))\n"
        ),
        b'',
    ),
    (
        'parse_own_moves_kwargs',
        b"                    history=None if move_histories is None else move_histories[i],**own_world)))\n",
        b"                    history=None if move_histories is None else move_histories[i])))\n",
    ),
)


def _authenticate_trap_ast(source_text: str) -> None:
    """Structurally authenticate the trap-layer AST anchors before byte reversal.

    Requires exactly one top-level OPTIONAL_KEYS assignment, one Masks class, and one
    compile_encoder function, and validates the complete frozenset({...}) expression with
    four distinct literal string keys (rejecting duplicate literals that set-equality hides).
    """
    module = ast.parse(source_text)
    opt_assigns = [
        node for node in module.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'OPTIONAL_KEYS' for t in node.targets)
    ]
    if len(opt_assigns) != 1:
        raise ValueError(f'expected exactly 1 OPTIONAL_KEYS assignment, found {len(opt_assigns)}')
    opt_node = opt_assigns[0]
    if len(opt_node.targets) != 1:
        raise ValueError('OPTIONAL_KEYS assignment must have a single target')
    call = opt_node.value
    if (
        not isinstance(call, ast.Call)
        or not isinstance(call.func, ast.Name)
        or call.func.id != 'frozenset'
        or len(call.args) != 1
        or call.keywords
        or not isinstance(call.args[0], ast.Set)
    ):
        raise ValueError('OPTIONAL_KEYS must be assigned an exact frozenset({...}) literal expression')
    elts = call.args[0].elts
    if not all(isinstance(elt, ast.Constant) and type(elt.value) is str for elt in elts):
        raise ValueError('OPTIONAL_KEYS elements must all be string literals')
    keys = [elt.value for elt in elts]
    if len(keys) != 4 or len(set(keys)) != 4 or frozenset(keys) != TRAP_OPTIONAL_KEYS:
        raise ValueError(
            f'OPTIONAL_KEYS must contain exactly 4 distinct literal keys {sorted(TRAP_OPTIONAL_KEYS)}, '
            f'got {keys!r}'
        )
    masks_classes = [node for node in module.body if isinstance(node, ast.ClassDef) and node.name == 'Masks']
    if len(masks_classes) != 1:
        raise ValueError(f'expected exactly 1 Masks class definition, found {len(masks_classes)}')
    compile_fns = [
        node for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == 'compile_encoder'
    ]
    if len(compile_fns) != 1:
        raise ValueError(f'expected exactly 1 compile_encoder definition, found {len(compile_fns)}')


def reverse_trap_switch_legality_bytes(source: bytes) -> bytes:
    """Authenticate and undo the exact 4-hunk trap-layer byte delta on ``gpu_engine/v4_encoder.py``."""
    if not isinstance(source, bytes):
        raise TypeError(f'expected raw bytes, got {type(source).__name__}')
    _authenticate_trap_ast(source.decode('utf-8'))
    out = source
    for name, current, restored in TRAP_V4_ENCODER_BYTE_HUNKS:
        count = out.count(current)
        if count != 1:
            raise ValueError(f'trap byte hunk {name!r} matched {count} times (expected exactly 1)')
        out = out.replace(current, restored, 1)
    return out


def reverse_part1_part2_v4_encoder_bytes(source: bytes) -> bytes:
    """Undo the exact Part 1/2 replay-rule byte delta (``05c28a4e..696ffd178``) on ``gpu_engine/v4_encoder.py``."""
    if not isinstance(source, bytes):
        raise TypeError(f'expected raw bytes, got {type(source).__name__}')
    out = source
    for name, current, restored in PART1_PART2_V4_ENCODER_BYTE_HUNKS:
        count = out.count(current)
        if count != 1:
            raise ValueError(f'Part 1/2 byte hunk {name!r} matched {count} times (expected exactly 1)')
        out = out.replace(current, restored, 1)
    return out


# Exact 2-hunk byte delta introduced by Trap Commit 4 (parse_own_requests strict instance
# switch_legality threading) on gpu_engine/v4_encoder.py; composed strictly BEFORE
# reverse_trap_switch_legality_bytes without weakening or modifying the Commit 1 trap reversal.
TRAP_COMMIT4_V4_ENCODER_BYTE_HUNKS: tuple[tuple[str, bytes, bytes], ...] = (
    (
        'imports.request_view',
        b"from . import private_self_moves, request_view\n",
        b"from . import private_self_moves\n",
    ),
    (
        'parse_own_requests.switch_legality_kwarg',
        (
            b"        rows.append(OwnFacts(private_actions.parse_action_facts(request,owner_side=owner,\n"
            b"                vocabulary=catalog.vocabulary,catalog=catalog.actions,switch_legality=request_view.instance_switch_legality(catalog.masks,default=None)),\n"
        ),
        (
            b"        rows.append(OwnFacts(private_actions.parse_action_facts(request,owner_side=owner,\n"
            b"                vocabulary=catalog.vocabulary,catalog=catalog.actions),\n"
        ),
    ),
)


def _authenticate_trap_commit4_ast(source_text: str) -> None:
    """Structurally authenticate the Commit 4 parse_own_requests strict instance switch_legality read."""
    module = ast.parse(source_text)
    rv_imports = [
        node for node in module.body
        if isinstance(node, ast.ImportFrom)
        and node.level == 1
        and node.module is None
        and any(alias.name == 'request_view' and alias.asname is None for alias in node.names)
    ]
    if len(rv_imports) != 1:
        raise ValueError(f'expected exactly 1 relative request_view import, found {len(rv_imports)}')
    parse_fns = [
        node for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == 'parse_own_requests'
    ]
    if len(parse_fns) != 1:
        raise ValueError(f'expected exactly 1 parse_own_requests definition, found {len(parse_fns)}')
    calls = [
        node for node in ast.walk(parse_fns[0])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == 'private_actions'
        and node.func.attr == 'parse_action_facts'
    ]
    if len(calls) != 1:
        raise ValueError(f'expected exactly 1 private_actions.parse_action_facts call, found {len(calls)}')
    sl_kws = [kw for kw in calls[0].keywords if kw.arg == 'switch_legality']
    expected = 'request_view.instance_switch_legality(catalog.masks, default=None)'
    if len(sl_kws) != 1 or ast.unparse(sl_kws[0].value) != expected:
        raise ValueError(f'parse_own_requests must pass exact switch_legality={expected}')


def reverse_trap_commit4_v4_encoder_bytes(source: bytes) -> bytes:
    """Authenticate and undo the exact 2-hunk Commit 4 byte delta on ``gpu_engine/v4_encoder.py``.

    Composed strictly BEFORE ``reverse_trap_switch_legality_bytes`` without weakening Commit 1's reversal.
    """
    if not isinstance(source, bytes):
        raise TypeError(f'expected raw bytes, got {type(source).__name__}')
    _authenticate_trap_commit4_ast(source.decode('utf-8'))
    out = source
    for name, current, restored in TRAP_COMMIT4_V4_ENCODER_BYTE_HUNKS:
        count = out.count(current)
        if count != 1:
            raise ValueError(f'Commit 4 byte hunk {name!r} matched {count} times (expected exactly 1)')
        out = out.replace(current, restored, 1)
    return out
