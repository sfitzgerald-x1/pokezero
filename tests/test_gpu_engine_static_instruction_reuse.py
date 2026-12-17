"""Compile expected instructions once; always traverse current catalog edges."""
import ast
import copy
from dataclasses import dataclass
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import jax.numpy as j
from gpu_engine import v4_encoder as e

BASE = 'de4180168925e163cb87d3220d58975086f8e96f'

# V2 self_moves (gpu_engine/private_self_moves.py) changed v4_encoder.py after the static-instruction reuse. Its documented
# delta, reversed below so the source-reverse pin still proves everything else is the original program: one import and two
# module constants added; three dataclass fields added; Masks.from_checkpoint, compile_encoder, parse_own_requests and
# encode changed exactly by these (current, original) replacements over ast.unparse; parse_own_requests' docstring grew.
SELF_MOVES_ADDED = frozenset({'OPTIONAL_KEYS', 'ENCODE_ONLY'})
SELF_MOVES_FIELDS = {'Masks': 'self_moves: bool = False', 'Catalog': 'self_moves: object = None', 'OwnFacts': 'self_moves: object = None'}
SELF_MOVES_DELTAS = {
    'Masks': (
        ("        from pokezero.observation import resolve_self_moves\n"
         "        required = set(cls.__dataclass_fields__) - OPTIONAL_KEYS\n"
         "        if not isinstance(values, dict) or not required <= set(values) <= set(cls.__dataclass_fields__):",
         "        if not isinstance(values, dict) or set(values) != set(cls.__dataclass_fields__):"),
        ("return cls(**{**values, 'self_moves': resolve_self_moves(values.get('self_moves'))})", "return cls(**values)")),
    'compile_encoder': (
        ("    self_moves = private_self_moves.compile_self_moves(moves, features, vocabulary) if masks.self_moves else None\n", ""),
        ("masks={k: v for k, v in feature_masks.items() if k not in ENCODE_ONLY}", "masks=feature_masks"),
        (", checkpoint_sha256, self_moves=self_moves)", ", checkpoint_sha256)")),
    'parse_own_requests': (
        ("owner_sides, own_lines=None, move_histories=None):", "owner_sides):"),
        ("    if own_lines is not None and len(own_lines) != len(requests):\n"
         "        raise ValueError('one own line history per request required')\n"
         "    if move_histories is not None and len(move_histories) != len(requests):\n"
         "        raise ValueError('one move history per request required')\n", ""),
        ("    own_world = None\n"
         "    if catalog.self_moves is not None and own_lines is not None:\n"
         "        from pokezero.own_moves import pressure_species\n"
         "        own_world = dict(simulator_revision=catalog_rules(catalog).revision, "
         "pressure_species=pressure_species(catalog.source))\n", ""),
        ("for i, (request, owner) in enumerate(zip(requests, owner_sides)):", "for request, owner in zip(requests, owner_sides):"),
        (", catalog.binding, None if catalog.self_moves is None or own_lines is None else private_self_moves.parse_own_moves("
         "request, owner_side=owner, catalog=catalog.self_moves, lines=own_lines[i], "
         "history=None if move_histories is None else move_histories[i], **own_world)))", ", catalog.binding))")),
    'encode': (
        ("    if catalog.masks.self_moves:\n"
         "        if catalog.self_moves is None or own.self_moves is None:\n"
         "            raise ValueError('self_moves requires the self-move catalog and own move facts (parse_own_requests own_lines)')\n"
         "        result = v4_assembly.overlay(result, private_self_moves.project(own.self_moves, mons, own.status, "
         "catalog.self_moves.device, observer_side=observer, exact_state=catalog.masks.exact_state), section='own')\n", ""),),
}
SELF_MOVES_DOCSTRINGS = {'parse_own_requests': 'Read only the supplied owning packets, never the opponent request.'}


def reverse_self_moves(module):
    """`module` without the V2 self_moves delta above; each replacement must match exactly once."""
    body = []
    for node in module.body:
        if (isinstance(node, ast.ImportFrom) and [a.name for a in node.names] == ['private_self_moves']
                or isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in SELF_MOVES_ADDED for t in node.targets)):
            continue
        name = getattr(node, 'name', None)
        if name in SELF_MOVES_FIELDS:
            kept = [n for n in node.body if ast.unparse(n) != SELF_MOVES_FIELDS[name]]
            assert len(kept) == len(node.body) - 1, name
            node.body = kept
        if name in SELF_MOVES_DOCSTRINGS:
            node.body[0].value.value = SELF_MOVES_DOCSTRINGS[name]
        if name in SELF_MOVES_DELTAS:
            text = ast.unparse(node)
            for new, original in SELF_MOVES_DELTAS[name]:
                assert text.count(new) == 1, (name, new)
                text = text.replace(new, original)
            node = ast.parse(text).body[0]
        body.append(node)
    module.body = body
    return module


# The Sleep Talk + Pressure ledger rule became a property of the replayed world's simulator revision: compile_encoder
# takes a required keyword-only simulator_revision, refuses an unregistered one first, and hands it to the move ledger.
# Its documented delta, reversed; each replacement must match exactly once.
SIMULATOR_REVISION_DELTA = (
    ('def compile_encoder(source, dex, vocabulary, *, simulator_revision, checkpoint_sha256, feature_masks):',
     'def compile_encoder(source, dex, vocabulary, *, checkpoint_sha256, feature_masks):'),
    ('    public_moves.ledger_rules(simulator_revision)\n', ''),
    ('moves = public_moves.compile_moves(source, dex, vocabulary, simulator_revision=simulator_revision)',
     'moves = public_moves.compile_moves(source, dex, vocabulary)'),
    ('sleep = public_sleep.compile_sleep(species, vocabulary, simulator_revision=simulator_revision)',
     'sleep = public_sleep.compile_sleep(species, vocabulary)'),
    ('switches = public_switch_evidence.compile_switch_evidence(source, species, abilities, simulator_revision=simulator_revision)',
     'switches = public_switch_evidence.compile_switch_evidence(source, species, abilities)'),
)


def reverse_simulator_revision(module):
    """`module` without the simulator revision delta above."""
    compiles = [i for i, n in enumerate(module.body) if getattr(n, 'name', None) == 'compile_encoder']
    assert len(compiles) == 1, compiles
    text = ast.unparse(module.body[compiles[0]])
    for added, original in SIMULATOR_REVISION_DELTA:
        assert text.count(added) == 1, added
        text = text.replace(added, original)
    module.body[compiles[0]] = ast.parse(text).body[0]
    return module


# Catalog admission (gpu_engine/replay_rules_device): the catalog's rules accessor and its one registration statement,
# two top-level nodes and nothing else; parse_own_requests' own-PP world derivation is in SELF_MOVES_DELTAS above.
CATALOG_RULES_ADDED = 'catalog_rules'
CATALOG_RULE_ALIASES = (
    ('moves', 'device', 'rules'),
    ('tendency', 'moves', 'device', 'rules'),
    ('context', 'moves', 'rules'),
    ('features', 'move_tables', 'rules'),
    ('sleep', 'rules'),
    ('context', 'sleep', 'rules'),
)


def reverse_catalog_rules(module):
    """`module` without the catalog admission delta: authenticate the catalog_rules def and the exact
    3-arg, zero-keyword registration call with the complete ordered six-alias tuple before deletion."""
    defs = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == CATALOG_RULES_ADDED]
    calls = [n for n in module.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
             and ast.unparse(n.value.func) == 'replay_rules_device._register_catalog_type']
    assert len(defs) == 1 and len(calls) == 1, (len(defs), len(calls))
    reg_call = calls[0].value
    assert len(reg_call.args) == 3 and not reg_call.keywords, (len(reg_call.args), reg_call.keywords)
    assert ast.unparse(reg_call.args[0]) == 'Catalog' and ast.unparse(reg_call.args[1]) == CATALOG_RULES_ADDED
    assert ast.literal_eval(reg_call.args[2]) == CATALOG_RULE_ALIASES, ast.unparse(reg_call.args[2])
    module.body = [n for n in module.body if n is not defs[0] and n is not calls[0]]
    return reverse_compiled_rules_snapshot(module)


# The replay-rule registry's compiled record in the static snapshot (the registry follow-up that made the move ledger's
# rules an interned registry record): one import alias and one _static_snapshot branch, each exactly once.
COMPILED_RULES_BRANCH = ("    if type(value) is replay_rules_device.CompiledRules:\n"
                         "        return (replay_rules_device.require_compiled(value), ())\n")


def reverse_compiled_rules_snapshot(module):
    """`module` without the compiled-rules snapshot delta above."""
    imports = [n for n in module.body if isinstance(n, ast.ImportFrom) and n.level == 1
               and any(a.name == 'replay_rules_device' for a in n.names)]
    assert len(imports) == 1, len(imports)
    imports[0].names = [a for a in imports[0].names if a.name != 'replay_rules_device']
    snapshots = [i for i, n in enumerate(module.body) if isinstance(n, ast.FunctionDef) and n.name == '_static_snapshot']
    assert len(snapshots) == 1, snapshots
    text = ast.unparse(module.body[snapshots[0]])
    assert text.count(COMPILED_RULES_BRANCH) == 1
    module.body[snapshots[0]] = ast.parse(text.replace(COMPILED_RULES_BRANCH, '')).body[0]
    return module


def reverse_law(module):
    """Remove the K3 set_posterior_law delta (pokezero.posterior_law_flag, 2026-12-03): an OPTIONAL fold-changing mask key,
    its Masks field, its from_checkpoint check and compile_encoder's pop when absent."""
    for index, node in enumerate(module.body):
        text = ast.unparse(node)
        if isinstance(node, ast.Assign) and text.startswith('OPTIONAL_KEYS = '):
            assert ast.literal_eval(node.value.args[0]) == {'self_moves', 'set_posterior_narrowing', 'set_posterior_law'}
            node.value.args[0] = ast.Set(elts=[ast.Constant('self_moves'), ast.Constant('set_posterior_narrowing')])
        elif getattr(node, 'name', None) == 'Masks':
            for added, original in (("    set_posterior_law: int | None = None\n", ''),
                                    ("            if key == 'set_posterior_law':\n"
                                     "                from pokezero.posterior_law_flag import check\n"
                                     "                check(value, context='checkpoint masks')\n"
                                     "            elif key == 'transition_token_budget':",
                                     "            if key == 'transition_token_budget':")):
                assert text.count(added) == 1, added
                text = text.replace(added, original)
            module.body[index] = ast.parse(text).body[0]
        elif getattr(node, 'name', None) == 'compile_encoder':
            added = ("    if masks.set_posterior_law is None:\n"
                     "        feature_masks.pop('set_posterior_law', None)\n")
            assert text.count(added) == 1
            module.body[index] = ast.parse(text.replace(added, '')).body[0]
        elif getattr(node, 'name', None) == 'encode':
            # Workstream P's B2 law (P5): the host fold's law inputs replace the summary, and the stored lanes are checked.
            for added, original in LAW_ENCODE_DELTA:
                assert text.count(added) == 1, added
                text = text.replace(added, original)
            module.body[index] = ast.parse(text).body[0]
    return module


LAW_ENCODE_DELTA = (
    ("    law = getattr(catalog.masks, 'set_posterior_law', None)\n"
     "    if law is not None:\n"
     "        from .set_posterior_features import LawInputs, apply_law\n"
     "        if catalog.masks.set_posterior_narrowing:\n"
     "            raise ValueError('set_posterior_law and set_posterior_narrowing are exclusive')\n"
     "        if type(set_posterior) is not LawInputs:\n"
     "            raise ValueError('set_posterior_law needs the host fold law inputs')\n"
     "        summary, posterior_ok = apply_law(summary, set_posterior, state.beliefs, catalog.source.device)\n"
     "        valid &= posterior_ok\n"
     "    elif catalog.masks.set_posterior_narrowing:\n", "    if catalog.masks.set_posterior_narrowing:\n"),
    ("    if law is not None:\n"
     "        weights = set_posterior.weights\n"
     "        from .public_belief_features import _bits\n"
     "        selected = _bits(posterior, weights.shape[-1])\n"
     "        weight_ok = jnp.all(jnp.isfinite(weights) & (weights >= 0) & ((weights > 0) == selected), axis=(1, 2))\n"
     "        weight_ok &= jnp.all(jnp.where(result.attention_mask[:, 7:13], jnp.abs(weights.sum(-1) - 1) < 1e-05, "
     "weights.sum(-1) == 0), axis=-1)\n"
     "        valid &= weight_ok\n"
     "    elif catalog.masks.set_posterior_narrowing:\n", "    if catalog.masks.set_posterior_narrowing:\n"),
    # P5 device parity: under the law the candidate-move ranking base is the law's support.
    ("    ranked = state.beliefs if law is None else state.beliefs._replace(hard=summary.effective)\n", ""),
    ("public_belief_features.project_opponent(ranked, summary,", "public_belief_features.project_opponent(state.beliefs, summary,"),
    ("mons, context, ranked, summary,", "mons, context, state.beliefs, summary,"),
    # The law's HELD bit on the opponent six (showdown.NUMERIC_ITEM_HELD).
    ("    if law is not None:\n"
     "        held = jnp.where(result.attention_mask[:, 7:13], (~context.items.removed[rows, 1 - jnp.clip(observer, 0, 1)])"
     ".astype(jnp.float32), 0)\n"
     "        result = result._replace(numeric_features=result.numeric_features.at[:, 7:13, "
     "reference.v4_numeric_index(reference.NUMERIC_ITEM_HELD)].set(held))\n"
     "        result = result._replace(numeric_written=result.numeric_written.at[:, 7:13, "
     "reference.v4_numeric_index(reference.NUMERIC_ITEM_HELD)].set(True))\n", ""),
)


# #2072 (category vocabulary extension) made compile_encoder copy the vocabulary with copy_category_vocabulary, which keeps
# the vocabulary's class; for a plain CategoryVocabulary it builds exactly the original constructor call. Its documented
# delta, reversed: one imported name and one statement in compile_encoder; each must match exactly once.
CATEGORY_COPY_IMPORT = 'from pokezero.category_vocab import CategoryVocabulary, copy_category_vocabulary'
CATEGORY_COPY_DELTA = ('vocabulary = copy_category_vocabulary(vocabulary, dict(vocabulary.aliases))',
                       'vocabulary = CategoryVocabulary(tuple(vocabulary.tokens), vocabulary.oov_buckets, dict(vocabulary.aliases))')


def reverse_category_copy(module):
    """`module` without the #2072 copy_category_vocabulary delta above."""
    imports = [i for i, n in enumerate(module.body) if isinstance(n, ast.ImportFrom) and ast.unparse(n) == CATEGORY_COPY_IMPORT]
    assert len(imports) == 1, imports
    module.body[imports[0]].names = module.body[imports[0]].names[:1]
    compiles = [i for i, n in enumerate(module.body) if getattr(n, 'name', None) == 'compile_encoder']
    assert len(compiles) == 1, compiles
    text = ast.unparse(module.body[compiles[0]])
    new, original = CATEGORY_COPY_DELTA
    assert text.count(new) == 1, new
    module.body[compiles[0]] = ast.parse(text.replace(new, original)).body[0]
    return module


def reverse_posterior(module):
    """Remove the reviewed Stage 2 delta before checking the earlier encoder pin."""
    for index, node in enumerate(module.body):
        text = ast.unparse(node)
        if isinstance(node, ast.Assign) and text.startswith('OPTIONAL_KEYS = '):
            assert ast.literal_eval(node.value.args[0]) == {'self_moves', 'set_posterior_narrowing'}
            node.value.args[0] = ast.Set(elts=[ast.Constant('self_moves')])
        elif getattr(node, 'name', None) == 'Masks':
            assert text.count('    set_posterior_narrowing: bool = False\n') == 1
            module.body[index] = ast.parse(text.replace('    set_posterior_narrowing: bool = False\n', '')).body[0]
        elif getattr(node, 'name', None) == 'compile_encoder':
            optional = ("    feature_masks = dict(feature_masks)\n"
                        "    if not masks.set_posterior_narrowing:\n"
                        "        feature_masks.pop('set_posterior_narrowing', None)\n")
            assert text.count(optional) == 1
            module.body[index] = ast.parse(text.replace(optional, '')).body[0]
        elif getattr(node, 'name', None) == 'encode':
            posterior = '    posterior = summary.effective[rows, jnp.clip(observer, 0, 1)]\n'
            delta = (
                ("observer_sides, set_posterior=None):", "observer_sides):"),
                ("    if catalog.masks.set_posterior_narrowing:\n"
                 "        if set_posterior is None:\n"
                 "            raise ValueError('source-bound set posterior inputs required')\n"
                 "        from .set_posterior_features import apply\n"
                 "        summary, posterior_ok = apply(summary, set_posterior, state.beliefs, catalog.source.device)\n"
                 "        valid &= posterior_ok\n", ''),
                (posterior + "    weights = beliefs.posterior_weights\n"
                 "    if catalog.masks.set_posterior_narrowing:\n"
                 "        weights = set_posterior.weights\n"
                 "        from .public_belief_features import _bits\n"
                 "        selected = _bits(posterior, weights.shape[-1])\n"
                 "        weight_ok = jnp.all(jnp.isfinite(weights) & (weights >= 0) & ((weights == 0) | selected), axis=(1, 2))\n"
                 "        weight_ok &= jnp.all(jnp.where(result.attention_mask[:, 7:13], jnp.abs(weights.sum(-1) - 1) < 1e-06, weights.sum(-1) == 0), axis=-1)\n"
                 "        valid &= weight_ok\n", ''),
                ("    return Encoded(result, jnp.where(admitted[:, None, None], posterior, 0), "
                 "jnp.where(admitted[:, None, None], weights, 0),", posterior +
                 "    return Encoded(result, jnp.where(admitted[:, None, None], posterior, 0), "
                 "jnp.where(admitted[:, None, None], beliefs.posterior_weights, 0),"),
            )
            for added, original in delta:
                assert text.count(added) == 1, added
                text = text.replace(added, original, 1)
            module.body[index] = ast.parse(text).body[0]
    return module


@dataclass
class Facts:
    tokens: object
    metadata: object
    sequence: object
    array: object


class StaticInstructionReuseTests(unittest.TestCase):
    def setUp(self):
        self.value = 10 ** 50
        self.facts = Facts(tuple('literal-'+str(i) for i in range(4)),
                           {'source': self.value}, [self.value], j.array([3], j.int32))
        self.catalog = object.__new__(e.Catalog)
        object.__setattr__(self.catalog, 'vocabulary', self.facts)
        self.record = (('vocabulary', e._static_snapshot(self.facts, set())),)
        self.plan = e._compile_static_plan(self.record)
        e._CATALOGS[self.catalog] = self.record
        e._STATIC_PLANS[self.catalog] = self.plan
        e._register_static_instructions(self.catalog, self.plan)

    def tearDown(self):
        e._STATIC_INSTRUCTION_CODES.pop(self.catalog, None)
        e._CATALOGS.pop(self.catalog, None)
        e._STATIC_PLANS.pop(self.catalog, None)
        self.assertIsNone(e._GUARD_PASS.get())

    def test_current_mutations_and_equal_replacements_still_refuse(self):
        code = e._STATIC_INSTRUCTION_CODES[self.catalog]
        previous = None
        changes = [
            (lambda: self.facts.metadata.__setitem__('source', self.value+1),
             lambda: self.facts.metadata.__setitem__('source', self.value)),
            (lambda: self.facts.sequence.append(self.value), lambda: self.facts.sequence.pop()),
            (lambda: setattr(self.facts, 'tokens', tuple(list(tokens))),
             lambda: setattr(self.facts, 'tokens', tokens)),
            (lambda: setattr(self.facts, 'metadata', dict(metadata)),
             lambda: setattr(self.facts, 'metadata', metadata)),
            (lambda: setattr(self.facts, 'array', j.array([3], j.int32)),
             lambda: setattr(self.facts, 'array', array)),
        ]
        tokens, metadata, array = self.facts.tokens, self.facts.metadata, self.facts.array
        for mutate, restore in changes:
            with e._driver_guard_pass():
                scope = e._GUARD_PASS.get()
                self.assertIsNot(scope, previous)
                previous = scope
                self.assertEqual(scope.completed, set())
                self.assertIs(scope.immutable_nodes(self.plan, self.catalog), code.flags)
                self.assertEqual(scope.plans, {})
                e.check_catalog(self.catalog)
                mutate()
                try:
                    with self.assertRaises(ValueError):
                        e.check_catalog(self.catalog)
                finally:
                    restore()
                e.check_catalog(self.catalog)
            self.assertFalse(scope.active)
            self.assertEqual(scope.completed, set())
        # A mutation before a new scope is also read, not a prior acceptance.
        self.facts.metadata['source'] = self.value+1
        with e._driver_guard_pass(), self.assertRaises(ValueError):
            e.check_catalog(self.catalog)
        self.facts.metadata['source'] = self.value

    def test_untrusted_or_replaced_instruction_lineage_uses_original_classifier(self):
        original = e._STATIC_INSTRUCTION_CODES[self.catalog]
        expected = e._GuardPass().immutable_nodes(self.plan)

        def fallback(plan):
            with e._driver_guard_pass():
                scope = e._GUARD_PASS.get()
                self.assertEqual(scope.immutable_nodes(plan, self.catalog), expected)
                self.assertIs(scope.plans[id(plan)][0], plan)
                e.check_catalog(self.catalog)
                self.facts.sequence.append(self.value)
                try:
                    with self.assertRaises(ValueError):
                        e.check_catalog(self.catalog)
                finally:
                    self.facts.sequence.pop()

        e._STATIC_INSTRUCTION_CODES.pop(self.catalog)
        fallback(self.plan)
        forged = e._StaticInstructionCode(self.plan, self.plan.nodes,
            (True,)*len(self.plan.nodes), original.classifier, original.array_type)
        e._STATIC_INSTRUCTION_CODES[self.catalog] = forged
        fallback(self.plan)
        e._STATIC_INSTRUCTION_CODES[self.catalog] = original
        replacement = e._compile_static_plan(self.record)
        e._STATIC_PLANS[self.catalog] = replacement
        fallback(replacement)
        e._STATIC_PLANS[self.catalog] = self.plan
        # Replaced policy/code is not executed through an old lineage.
        with patch.object(e, '_compile_immutable_instructions', side_effect=AssertionError('untrusted code')) as changed:
            fallback(self.plan)
            changed.assert_not_called()
        origin = e._STATIC_INSTRUCTION_ORIGINS.pop(original)
        try:
            fallback(self.plan)
        finally:
            e._STATIC_INSTRUCTION_ORIGINS[original] = origin

    def test_genuine_encoder_factory_registers_only_expected_instruction_code(self):
        import test_gpu_engine_v4_encoder as fixture
        fixture.V4EncoderTests.setUpClass()
        catalog = fixture.V4EncoderTests.catalog
        plan = e._STATIC_PLANS[catalog]
        code = e._STATIC_INSTRUCTION_CODES[catalog]
        self.assertEqual(code.flags, e._GuardPass().immutable_nodes(plan))
        self.assertTrue(any(code.flags))
        prior = None
        for _ in range(2):
            with e._driver_guard_pass():
                current = e._GUARD_PASS.get()
                self.assertIsNot(current, prior)
                prior = current
                self.assertEqual(current.completed, set())
                self.assertIs(current.immutable_nodes(plan, catalog), code.flags)
                self.assertEqual(current.plans, {})
                e.check_catalog(catalog)
            self.assertFalse(current.active)
            self.assertEqual(current.completed, set())

    def test_source_reverse_is_exact_original_program(self):
        from _trap_v4_encoder_reversal import (
            reverse_trap_commit4_v4_encoder_bytes,
            reverse_trap_switch_legality_bytes,
        )
        root = Path(__file__).resolve().parents[1]
        old = subprocess.check_output(['git', 'show', BASE+':gpu_engine/v4_encoder.py'], cwd=root, text=True)
        # Apply Commit 4's exact 2-hunk byte reversal strictly BEFORE Commit 1's 4-hunk trap reversal,
        # BEFORE parsing and BEFORE unchanged reverse_law.
        after_c4 = reverse_trap_commit4_v4_encoder_bytes(Path(e.__file__).read_bytes())
        current = ast.parse(reverse_trap_switch_legality_bytes(after_c4).decode('utf-8'))
        additions = {'_StaticInstructionCode', '_compile_immutable_instructions', '_register_static_instructions'}
        registries = {'_STATIC_INSTRUCTION_CODES', '_STATIC_INSTRUCTION_ORIGINS'}
        current.body = [n for n in current.body if not (
            isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in additions
            or isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in registries for t in n.targets))]
        guard = next(n for n in current.body if isinstance(n, ast.ClassDef) and n.name == '_GuardPass')
        method = next(n for n in guard.body if isinstance(n, ast.FunctionDef) and n.name == 'immutable_nodes')
        method.args.args = method.args.args[:2]
        method.args.defaults = []
        start = next(i for i, n in enumerate(method.body) if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'key' for t in n.targets))
        method.body = method.body[start:]
        class Reverse(ast.NodeTransformer):
            def visit_Call(self, node):
                self.generic_visit(node)
                if isinstance(node.func, ast.Attribute) and ast.unparse(node.func) == 'scope.immutable_nodes':
                    node.args = node.args[:1]
                return node
            def visit_Expr(self, node):
                if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == '_register_static_instructions':
                    return None
                return self.generic_visit(node)
        current = Reverse().visit(current)
        current = reverse_category_copy(reverse_self_moves(reverse_posterior(reverse_law(reverse_simulator_revision(
            reverse_catalog_rules(current))))))
        self.assertEqual(ast.dump(current, include_attributes=False), ast.dump(ast.parse(old), include_attributes=False))
        path='gpu_engine/engine_retained_encoder_driver.py'
        self.assertEqual((root/path).read_bytes(),subprocess.check_output(['git','show','b8092a85:'+path],cwd=root))
        # Re-certified literal pins may change; every guard statement and the
        # complete source inventory remain bound to the integrated baseline.
        from gpu_engine import engine_source_frame_witness as witness
        witness._source()
        path='gpu_engine/engine_source_frame_witness.py'
        def without_pins(text):
            tree=ast.parse(text)
            tree.body=[n for n in tree.body if not(isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='SOURCE_PINS'for t in n.targets))]
            return tree
        dump=lambda tree:ast.dump(tree,include_attributes=False)
        # The reviewed witness body is integration 11ce1be7's (M2's 7476bce7 moved ENCORE's cutpoints from 12 to 16),
        # plus exactly the reviewed narrow wave-1 delta (W13, round-2 verdict section 2): one inserted import
        # `from . import residual_order` directly after the powder import, and the single ENCORE assignment
        # `16 -> 2+residual_order.EVENTS`. Everything else in the non-pin AST must equal 11ce1be7's.
        import_site='from . import engine_sleep_powder_callbacks as powder'
        old_encore='regular[risks.Branch.ENCORE - 1] = 16'
        new_encore='regular[risks.Branch.ENCORE - 1] = 2 + residual_order.EVENTS'
        binds_residual_order=lambda tree:any(isinstance(n,ast.alias)and(n.asname or n.name)=='residual_order'for n in ast.walk(tree))
        assigns=lambda tree,text:[n for n in ast.walk(tree)if isinstance(n,ast.Assign)and ast.unparse(n)==text]
        def apply_wave1_delta(old,encore_value='2 + residual_order.EVENTS',insert_import=True):
            tree=copy.deepcopy(old)
            sites=[i for i,n in enumerate(tree.body)if isinstance(n,ast.ImportFrom)and ast.unparse(n)==import_site]
            self.assertEqual(len(sites),1,'import insertion site must be unique at 11ce1be7')
            self.assertFalse(binds_residual_order(tree),'11ce1be7 must not already import residual_order')
            targets=assigns(tree,old_encore)
            self.assertEqual(len(targets),1,'old ENCORE expression must be unique at 11ce1be7')
            targets[0].value=ast.parse(encore_value,mode='eval').body
            if insert_import:tree.body.insert(sites[0]+1,ast.parse('from . import residual_order').body[0])
            return tree
        old=without_pins(subprocess.check_output(['git','show','11ce1be7:'+path],cwd=root,text=True))
        new=without_pins((root/path).read_text())
        self.assertEqual(len(assigns(new,new_encore)),1)
        self.assertEqual(assigns(new,old_encore),[])
        self.assertEqual(dump(new),dump(apply_wave1_delta(old)))
        # Negative controls: the undeclared baseline, each half of the delta alone, a literal 22 in place of the
        # derivation, and an unrelated mutation elsewhere in the current body must each be rejected.
        self.assertNotEqual(dump(new),dump(old))
        self.assertNotEqual(dump(new),dump(apply_wave1_delta(old,encore_value='16')))
        self.assertNotEqual(dump(new),dump(apply_wave1_delta(old,insert_import=False)))
        self.assertNotEqual(dump(new),dump(apply_wave1_delta(old,encore_value='22')))
        mutated=copy.deepcopy(new)
        frame_end=assigns(mutated,'regular[risks.Branch.FRAME_END - 1] = 1')
        self.assertEqual(len(frame_end),1)
        frame_end[0].value=ast.Constant(2)
        self.assertNotEqual(dump(mutated),dump(apply_wave1_delta(old)))

    def test_trap_byte_reversal_and_catalog_registration_mutation_controls(self):
        from _trap_v4_encoder_reversal import (
            reverse_trap_commit4_v4_encoder_bytes,
            reverse_trap_switch_legality_bytes,
        )
        raw_c4 = Path(e.__file__).read_bytes()
        # Positive baseline: Commit 4 reverses strictly BEFORE Commit 1, leaving no switch_legality bytes.
        raw = reverse_trap_commit4_v4_encoder_bytes(raw_c4)
        restored = reverse_trap_switch_legality_bytes(raw)
        self.assertNotIn(b'switch_legality', restored)
        for label, old_b, new_b in (
            (
                'commit4_missing_kwarg',
                b",switch_legality=request_view.instance_switch_legality(catalog.masks,default=None)),\n",
                b"),\n",
            ),
            (
                'commit4_weakened_getattr',
                b"switch_legality=request_view.instance_switch_legality(catalog.masks,default=None)",
                b"switch_legality=getattr(catalog.masks,'switch_legality',None)",
            ),
            (
                'commit4_weakened_default_execution',
                b"switch_legality=request_view.instance_switch_legality(catalog.masks,default=None)",
                b"switch_legality=request_view.instance_switch_legality(catalog.masks,default='execution')",
            ),
        ):
            with self.subTest(mutation=label):
                self.assertEqual(raw_c4.count(old_b), 1, label)
                with self.assertRaises(ValueError):
                    reverse_trap_commit4_v4_encoder_bytes(raw_c4.replace(old_b, new_b, 1))
        mutations = (
            # Duplicate key (5 elements including duplicate)
            (
                'duplicate_key_5',
                b"OPTIONAL_KEYS=frozenset({'self_moves','set_posterior_narrowing','set_posterior_law','switch_legality'})",
                b"OPTIONAL_KEYS=frozenset({'self_moves','self_moves','set_posterior_narrowing','set_posterior_law','switch_legality'})",
            ),
            # Duplicate key concealing a missing key (4 elements, 3 distinct)
            (
                'duplicate_key_4_concealing_missing',
                b"OPTIONAL_KEYS=frozenset({'self_moves','set_posterior_narrowing','set_posterior_law','switch_legality'})",
                b"OPTIONAL_KEYS=frozenset({'self_moves','self_moves','set_posterior_narrowing','switch_legality'})",
            ),
            # Missing key
            (
                'missing_key',
                b"OPTIONAL_KEYS=frozenset({'self_moves','set_posterior_narrowing','set_posterior_law','switch_legality'})",
                b"OPTIONAL_KEYS=frozenset({'self_moves','set_posterior_narrowing','set_posterior_law'})",
            ),
            # Changed default on Masks.switch_legality
            (
                'changed_default',
                b"    switch_legality: str = 'execution'\n",
                b"    switch_legality: str = 'request'\n",
            ),
            # Weakened validation in Masks.from_checkpoint
            (
                'weakened_validation',
                b"                if type(value) is not str or value not in ('execution','request'):\n",
                b"                if not isinstance(value, str) or value not in ('execution','request'):\n",
            ),
            # Incorrect binding pop in compile_encoder
            (
                'incorrect_binding_pop',
                b"    if binding_masks.get('switch_legality')=='execution':binding_masks.pop('switch_legality')\n",
                b"    if binding_masks.get('switch_legality')=='request':binding_masks.pop('switch_legality')\n",
            ),
        )
        for label, old_b, new_b in mutations:
            with self.subTest(mutation=label):
                self.assertEqual(raw.count(old_b), 1, label)
                with self.assertRaises(ValueError):
                    reverse_trap_switch_legality_bytes(raw.replace(old_b, new_b, 1))
        # Catalog registration mutation controls: keyword arg or wrong alias tuple must refuse.
        base_tree = ast.parse(restored.decode('utf-8'))
        kw_tree = copy.deepcopy(base_tree)
        reg = next(n.value for n in kw_tree.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                   and ast.unparse(n.value.func) == 'replay_rules_device._register_catalog_type')
        reg.keywords.append(ast.keyword(arg='extra', value=ast.Constant(True)))
        with self.assertRaises(AssertionError):
            reverse_catalog_rules(kw_tree)
        alias_tree = copy.deepcopy(base_tree)
        reg2 = next(n.value for n in alias_tree.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                    and ast.unparse(n.value.func) == 'replay_rules_device._register_catalog_type')
        reg2.args[2] = ast.Tuple(elts=reg2.args[2].elts[:-1], ctx=ast.Load())
        with self.assertRaises(AssertionError):
            reverse_catalog_rules(alias_tree)


if __name__ == '__main__':
    unittest.main()
