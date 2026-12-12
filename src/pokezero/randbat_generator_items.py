"""Which held items the Gen 3 random-battle generator can assign, read from its TypeScript source.

The base category vocabulary's item rows come from a pinned list (``randbat_vocab.GEN3_RANDBAT_ITEMS``). This module
extracts, with a small token-level reader of the generator source (``data/random-battles/gen3/teams.ts``), every item the
generator's code can assign, so that a checkout whose generator assigns a different set of items is refused instead of
encoded through the spare rows.

The reader understands comments, string escapes, template literals and regular-expression literals, so a name inside a
comment does not count and an escaped name does. It looks at:
  * every ``return`` expression of the generator's own ``getItem`` method;
  * every assignment to ``item`` inside its own ``randomSet`` method;
  * every ``.item = ...`` assignment and ``item: ...`` object property anywhere in the file.
An expression must be a string literal, a template literal without substitutions, ``undefined``, a conditional
expression whose branches are such expressions, or (for ``item`` assignments) a call of ``this.getItem(...)``.
Anything else, a literal that is not a Gen 3 item, or a missing ``getItem``/``randomSet`` is REFUSED: this module never
drops what it cannot classify.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class GeneratorItemsError(ValueError):
    """The generator source assigns items in a way this reader cannot classify, or names a non-item."""


@dataclass(frozen=True)
class Token:
    kind: str      # 'ident', 'num', 'str' (decoded), 'tmpl' (decoded, no substitution), 'tmpl_dynamic', 'regex', 'punct'
    value: str
    line: int


_PUNCTUATORS = sorted(('>>>=', '...', '===', '!==', '**=', '<<=', '>>=', '>>>', '&&=', '||=', '??=',
                       '=>', '==', '!=', '<=', '>=', '&&', '||', '??', '?.', '++', '--', '+=', '-=', '*=', '/=', '%=',
                       '&=', '|=', '^=', '**', '<<', '>>',
                       '{', '}', '(', ')', '[', ']', ';', ',', '<', '>', '+', '-', '*', '/', '%', '&', '|', '^', '!',
                       '~', '?', ':', '=', '.', '@', '#'), key=len, reverse=True)
_ESCAPES = {'n': '\n', 't': '\t', 'r': '\r', 'b': '\b', 'f': '\f', 'v': '\v', '0': '\0'}
# After these tokens a '/' starts a regular expression rather than a division.
_REGEX_AFTER_PUNCT = set('({[,;:=!&|?+-*%~^<>') | {'=>', '==', '===', '!=', '!==', '&&', '||', '??', 'return'}


def _decode_escape(text: str, i: int) -> tuple[str, int]:
    """Decode the escape starting at text[i] == '\\'; return (character(s), index after it)."""
    c = text[i + 1]
    if c in _ESCAPES:
        return _ESCAPES[c], i + 2
    if c == 'x':
        return chr(int(text[i + 2:i + 4], 16)), i + 4
    if c == 'u':
        if text[i + 2] == '{':
            end = text.index('}', i + 3)
            return chr(int(text[i + 3:end], 16)), end + 1
        return chr(int(text[i + 2:i + 6], 16)), i + 6
    if c == '\r' and text[i + 2:i + 3] == '\n':
        return '', i + 3
    if c in '\n\r\u2028\u2029':
        return '', i + 2
    return c, i + 2


def tokenize(text: str) -> list[Token]:
    """Tokens of a TypeScript source, comments dropped, string and template literals decoded."""
    tokens: list[Token] = []
    i, line, n = 0, 1, len(text)
    while i < n:
        c = text[i]
        if c == '\n':
            line += 1; i += 1; continue
        if c in ' \t\r\ufeff\u00a0':
            i += 1; continue
        if text.startswith('//', i):
            end = text.find('\n', i)
            i = n if end < 0 else end
            continue
        if text.startswith('/*', i):
            end = text.find('*/', i + 2)
            if end < 0:
                raise GeneratorItemsError(f'unterminated block comment at line {line}')
            line += text.count('\n', i, end)
            i = end + 2
            continue
        if c in '\'"':
            out, j = [], i + 1
            while True:
                if j >= n or text[j] == '\n':
                    raise GeneratorItemsError(f'unterminated string at line {line}')
                if text[j] == c:
                    break
                if text[j] == '\\':
                    ch, j = _decode_escape(text, j)
                    out.append(ch)
                else:
                    out.append(text[j]); j += 1
            tokens.append(Token('str', ''.join(out), line))
            i = j + 1
            continue
        if c == '`':
            out, j, dynamic, start_line = [], i + 1, False, line
            while True:
                if j >= n:
                    raise GeneratorItemsError(f'unterminated template literal at line {start_line}')
                ch = text[j]
                if ch == '`':
                    break
                if ch == '\\':
                    dec, j = _decode_escape(text, j)
                    out.append(dec)
                    continue
                if text.startswith('${', j):
                    dynamic, depth, j = True, 1, j + 2
                    while depth:   # skip the substitution (strings inside it are rare in this file; nested braces count)
                        if j >= n:
                            raise GeneratorItemsError(f'unterminated template substitution at line {start_line}')
                        depth += {'{': 1, '}': -1}.get(text[j], 0)
                        line += text[j] == '\n'
                        j += 1
                    continue
                line += ch == '\n'
                out.append(ch); j += 1
            tokens.append(Token('tmpl_dynamic' if dynamic else 'tmpl', ''.join(out), start_line))
            i = j + 1
            continue
        if c == '/':
            previous = tokens[-1] if tokens else None
            if previous is None or (previous.kind == 'punct' and previous.value in _REGEX_AFTER_PUNCT) or (
                    previous.kind == 'ident' and previous.value in ('return', 'typeof', 'case', 'in', 'of')):
                j, in_class = i + 1, False
                while True:
                    if j >= n or text[j] == '\n':
                        raise GeneratorItemsError(f'unterminated regular expression at line {line}')
                    ch = text[j]
                    if ch == '\\':
                        j += 2; continue
                    if ch == '[':
                        in_class = True
                    elif ch == ']':
                        in_class = False
                    elif ch == '/' and not in_class:
                        break
                    j += 1
                j += 1
                while j < n and (text[j].isalnum() or text[j] == '_'):
                    j += 1
                tokens.append(Token('regex', text[i:j], line))
                i = j
                continue
        if c.isalpha() or c in '_$':
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] in '_$'):
                j += 1
            tokens.append(Token('ident', text[i:j], line))
            i = j
            continue
        if c.isdigit():
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] in '._'):
                j += 1
            tokens.append(Token('num', text[i:j], line))
            i = j
            continue
        for p in _PUNCTUATORS:
            if text.startswith(p, i):
                tokens.append(Token('punct', p, line))
                i += len(p)
                break
        else:
            raise GeneratorItemsError(f'unexpected character {c!r} at line {line}')
    return tokens


_OPEN, _CLOSE = {'(': ')', '[': ']', '{': '}'}, {')', ']', '}'}


def _match(tokens: list[Token], i: int) -> int:
    """Index of the bracket closing tokens[i]."""
    depth = 0
    for j in range(i, len(tokens)):
        t = tokens[j]
        if t.kind == 'punct' and t.value in _OPEN:
            depth += 1
        elif t.kind == 'punct' and t.value in _CLOSE:
            depth -= 1
            if depth == 0:
                return j
    raise GeneratorItemsError(f'unbalanced bracket at line {tokens[i].line}')


def _method_body(tokens: list[Token], name: str) -> tuple[int, int]:
    """(first, last) token indexes of the body of the method ``name`` defined in this file (not a call ``x.name(``)."""
    found = []
    for i, t in enumerate(tokens):
        if (t.kind == 'ident' and t.value == name and i + 1 < len(tokens) and tokens[i + 1].value == '('
                and not (i and tokens[i - 1].value in ('.', '?.'))):
            close = _match(tokens, i + 1)
            j = close + 1
            while j < len(tokens) and tokens[j].value != '{':
                if tokens[j].value in (';', '}'):
                    break
                j += 1
            if j < len(tokens) and tokens[j].value == '{':
                found.append((j + 1, _match(tokens, j) - 1))
    if len(found) != 1:
        raise GeneratorItemsError(f'expected exactly one {name}() definition in the generator, found {len(found)}')
    return found[0]


def _expression_end(tokens: list[Token], i: int, stops=(';',)) -> int:
    """Index just past the expression starting at i: up to a stop token at depth 0, or the closing bracket of the
    enclosing block (a statement without a semicolon)."""
    depth = 0
    for j in range(i, len(tokens)):
        t = tokens[j]
        if t.kind == 'punct' and t.value in _OPEN:
            depth += 1
        elif t.kind == 'punct' and t.value in _CLOSE:
            if depth == 0:
                return j
            depth -= 1
        elif depth == 0 and t.kind == 'punct' and t.value in stops:
            return j
    return len(tokens)


def _text(tokens: list[Token]) -> str:
    return ' '.join(t.value if t.kind not in ('str', 'tmpl') else repr(t.value) for t in tokens)


def _top_level(tokens: list[Token], value: str, start: int = 0) -> int:
    depth = 0
    for j in range(start, len(tokens)):
        t = tokens[j]
        if t.kind == 'punct' and t.value in _OPEN:
            depth += 1
        elif t.kind == 'punct' and t.value in _CLOSE:
            depth -= 1
        elif depth == 0 and t.kind == 'punct' and t.value == value:
            return j
    return -1


def classify(tokens: list[Token], *, allow_get_item: bool = False) -> set[str]:
    """The string values an expression can take, or GeneratorItemsError if it is not a literal, ``undefined``, a
    conditional over such expressions, or (when allowed) a call of ``this.getItem(...)``."""
    while len(tokens) >= 2 and tokens[0].value == '(' and _match(tokens, 0) == len(tokens) - 1:
        tokens = tokens[1:-1]
    if len(tokens) == 1 and tokens[0].kind in ('str', 'tmpl'):
        return {tokens[0].value}
    if len(tokens) == 1 and tokens[0].kind == 'ident' and tokens[0].value == 'undefined':
        return set()
    if (allow_get_item and len(tokens) >= 5 and [t.value for t in tokens[:4]] == ['this', '.', 'getItem', '(']
            and _match(tokens, 3) == len(tokens) - 1):
        return set()
    question = _top_level(tokens, '?')
    if question > 0:
        # Find the ':' matching this '?', counting nested conditionals in the true branch.
        depth, nested, colon = 0, 0, -1
        for j in range(question + 1, len(tokens)):
            t = tokens[j]
            if t.kind == 'punct' and t.value in _OPEN:
                depth += 1
            elif t.kind == 'punct' and t.value in _CLOSE:
                depth -= 1
            elif depth == 0 and t.kind == 'punct' and t.value == '?':
                nested += 1
            elif depth == 0 and t.kind == 'punct' and t.value == ':':
                if nested:
                    nested -= 1
                else:
                    colon = j
                    break
        if colon > question + 1 and colon < len(tokens) - 1:
            return (classify(tokens[question + 1:colon], allow_get_item=allow_get_item)
                    | classify(tokens[colon + 1:], allow_get_item=allow_get_item))
    line = tokens[0].line if tokens else '?'
    raise GeneratorItemsError(f'cannot classify an item expression at line {line}: {_text(tokens)[:200]}')


def generator_item_literals(source: str) -> set[str]:
    """Every string value the generator source can assign as a held item (see the module docstring)."""
    tokens = tokenize(source)
    values: set[str] = set()
    first, last = _method_body(tokens, 'getItem')
    for i in range(first, last + 1):
        t = tokens[i]
        if t.kind == 'ident' and t.value == 'return':
            end = _expression_end(tokens, i + 1)
            values |= classify(tokens[i + 1:end])
    first, last = _method_body(tokens, 'randomSet')
    for i in range(first, last + 1):
        t = tokens[i]
        if (t.kind == 'ident' and t.value == 'item' and tokens[i - 1].value not in ('.', '?.')
                and tokens[i + 1].kind == 'punct' and tokens[i + 1].value == '='):
            end = _expression_end(tokens, i + 2, stops=(';', ','))
            values |= classify(tokens[i + 2:end], allow_get_item=True)
        elif (t.kind == 'ident' and t.value == 'item' and tokens[i - 1].value not in ('.', '?.')
              and tokens[i + 1].kind == 'punct' and tokens[i + 1].value in ('+=', '||=', '??=', '&&=')):
            raise GeneratorItemsError(f'cannot classify a compound item assignment at line {t.line}')
    for i, t in enumerate(tokens):
        if t.kind != 'ident' or t.value != 'item' or i + 1 >= len(tokens):
            continue
        after = tokens[i + 1]
        if tokens[i - 1].value in ('.', '?.') and after.kind == 'punct' and after.value == '=':
            end = _expression_end(tokens, i + 2, stops=(';', ','))
            values |= classify(tokens[i + 2:end], allow_get_item=True)
        elif after.kind == 'punct' and after.value == ':' and tokens[i - 1].value in ('{', ','):
            end = _expression_end(tokens, i + 2, stops=(',',))
            value = tokens[i + 2:end]
            if not (len(value) == 1 and value[0].kind == 'ident' and value[0].value == 'item'):
                values |= classify(value, allow_get_item=True)
    return values


def generator_items(showdown_root: str | Path, item_names: dict[str, str]) -> set[str]:
    """Item ids the Gen 3 generator at ``showdown_root`` can assign. ``item_names`` maps Gen 3 item ids to display names;
    a literal is an item when its id (lowercase alphanumerics) is one of them. Any other literal is refused."""
    path = Path(showdown_root) / 'data' / 'random-battles' / 'gen3' / 'teams.ts'
    literals = generator_item_literals(path.read_text(encoding='utf-8'))
    ids = set()
    for literal in literals:
        item = ''.join(ch for ch in literal.lower() if ch.isalnum())
        if item not in item_names:
            raise GeneratorItemsError(f'the generator assigns {literal!r}, which is not a Gen 3 item')
        ids.add(item)
    return ids
