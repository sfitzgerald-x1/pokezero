"""Exact-site exceptions to the structural guard (tests/replay_rule_search.guard).

The guard's general rule is untouched: a branch on a revision that does more than refuse is a finding. An exception
names ONE reviewed site, keyed by its file, its enclosing qualified name and the hash of its exact AST subtree (the
If/While node with its condition, body and successor branches), never a line number or a whole module:

    (relative, qualname, subtree_sha256): {'reason': <the guard's reason>, 'rationale': <why it selects no rule>,
                                           'layers_from': <the LANDED_PARTS name of the part that introduces it>}

qualname is the dotted chain of enclosing class and function names ('' at module level). subtree_sha256 is the
sha256 of ast.dump(node, annotate_fields=True, include_attributes=False) under the repository's Python, so a line
shift keeps the key and any change of a token in the condition, the body or a successor branch breaks it.

An entry drops only its own reason on only its own node; nested nodes are separate guard findings and stay in. Where
its part has landed the site must match exactly once, and below that layer not at all, so a changed, duplicated or
early site fails rather than passing silently.
"""
from __future__ import annotations

import ast
import hashlib

GUARD_EXCEPTIONS = {
    # Part 1: a supplied own-move history built for another simulator revision is refused; it selects no battle rule.
    ('gpu_engine/private_self_moves.py', 'parse_own_moves',
     '216401baae874dfbb6017898f07c01698ce213226eadd23c0ad975fd2000d497'): {
        'reason': 'branches on a revision',
        'rationale': 'revision mismatch refusal; selects no battle rule',
        'layers_from': 'part 1',
    },
    # Part 3: the witnessed verdict fails a receipt read from a simulator checkout other than the registered one; it
    # validates the receipt's identity and selects no battle rule.
    ('gpu_engine/pin_gate_witness.py', 'derive_witnessed_verdict',
     '288c3c62b3f97c37256f4eb87b0918a59209ec64346ac95f363f7f7264deef5a'): {
        'reason': 'branches on a revision',
        'rationale': 'receipt-identity validation; selects no battle rule',
        'layers_from': 'part 3',
    },
}


def subtree_sha256(node: ast.AST) -> str:
    return hashlib.sha256(ast.dump(node, annotate_fields=True, include_attributes=False).encode()).hexdigest()


def _sites(tree: ast.AST):
    """(qualname, node) for every If/While node, with its enclosing class/function chain."""
    out = []

    def visit(node, names):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                visit(child, names + (child.name,))
                continue
            if isinstance(child, (ast.If, ast.While)):
                out.append(('.'.join(names), child))
            visit(child, names)

    visit(tree, ())
    return out


def site_matches(text: str, key) -> list:
    """Every If/While node in ``text`` whose enclosing qualname and subtree hash equal ``key``'s."""
    _relative, qualname, digest = key
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    return [node for name, node in _sites(tree) if name == qualname and subtree_sha256(node) == digest]


def exempt_findings(relative: str, text: str, findings, landed) -> list:
    """``findings`` ([(line, reason)] from guard(text)) less the findings an applicable entry names exactly: the
    entry's reason on the one node that entry matches. Every other finding, nested ones included, stays."""
    exempt = set()
    for key, entry in GUARD_EXCEPTIONS.items():
        if key[0] != relative or entry['layers_from'] not in landed:
            continue
        nodes = site_matches(text, key)
        if len(nodes) == 1:
            exempt.add((nodes[0].lineno, entry['reason']))
    return [f for f in findings if tuple(f) not in exempt]


def exact_site_problems(texts, landed) -> dict:
    """{key: problem} for every entry whose site does not match exactly once where its part has landed, or matches
    at all below it. ``texts`` maps each enrolled relative path to its source."""
    problems = {}
    for key, entry in GUARD_EXCEPTIONS.items():
        text = texts.get(key[0])
        count = 0 if text is None else len(site_matches(text, key))
        expected = 1 if entry['layers_from'] in landed else 0
        if count != expected:
            problems[key] = f'{count} matching sites, {expected} required ({entry["layers_from"]} landed: {expected == 1})'
        if not entry.get('rationale'):
            problems[key] = 'no recorded rationale'
    return problems


def require_exact_sites(texts, landed) -> None:
    """Refuse (AssertionError) unless every entry matches exactly once where its part has landed and not at all below."""
    problems = exact_site_problems(texts, landed)
    if problems:
        raise AssertionError(f'structural guard exceptions do not match their exact sites: {problems}')
