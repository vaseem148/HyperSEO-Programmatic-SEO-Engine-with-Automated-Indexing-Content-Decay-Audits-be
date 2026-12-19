"""A tiny, safe expression language for dataset filters and conditional sections.

Examples::

    deal == "rent" and listings >= 5
    not (service == "pool-cleaning" and has_villas == false)
    len(metro_station) > 0 or community in ["Dubai Marina", "JLT"]

It is tokenised and parsed by hand (recursive descent) into a small AST and evaluated by walking
that AST. Python's `eval` is never involved, so there is no way to reach attributes, imports or
builtins: the only things an expression can touch are the row's fields and five pure functions.
Size, depth and token limits keep pathological input cheap.
"""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

MAX_SOURCE = 500
MAX_TOKENS = 200
MAX_DEPTH = 24

Value = str | int | float | bool | None | list[Any]


class ExprError(ValueError):
    def __init__(self, message: str, position: int = 0) -> None:
        super().__init__(f"{message} (at character {position + 1})")
        self.message = message
        self.position = position


TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<number>\d+(?:\.\d+)?)
  | (?P<string>"(?:[^"\\]|\\.){0,200}"|'(?:[^'\\]|\\.){0,200}')
  | (?P<op>==|!=|<=|>=|<|>|\+|-|\*|/|\(|\)|\[|\]|,)
  | (?P<name>[A-Za-z_][A-Za-z0-9_]{0,63})
    """,
    re.VERBOSE,
)
KEYWORDS = {"and", "or", "not", "in", "true", "false", "null", "contains"}


@dataclass(frozen=True)
class Token:
    kind: str  # number | string | op | name | kw | end
    text: str
    pos: int


def tokenize(source: str) -> list[Token]:
    if len(source) > MAX_SOURCE:
        raise ExprError(f"Expression is longer than {MAX_SOURCE} characters")
    out: list[Token] = []
    pos = 0
    while pos < len(source):
        match = TOKEN_RE.match(source, pos)
        if match is None:
            raise ExprError(f"Unexpected character {source[pos]!r}", pos)
        kind = match.lastgroup or ""
        text = match.group()
        if kind != "ws":
            if kind == "name" and text in KEYWORDS:
                kind = "kw"
            out.append(Token(kind, text, pos))
            if len(out) > MAX_TOKENS:
                raise ExprError("Expression is too long", pos)
        pos = match.end()
    out.append(Token("end", "", len(source)))
    return out


# AST nodes are plain tuples: ("lit", value) ("var", name) ("not", node) ("neg", node)
# ("bin", op, left, right) ("list", [nodes]) ("call", name, [nodes])
Node = tuple[Any, ...]

FUNCTIONS: dict[str, Callable[[Value], Value]] = {
    "len": lambda v: len(v) if isinstance(v, str | list) else 0,
    "lower": lambda v: v.lower() if isinstance(v, str) else v,
    "upper": lambda v: v.upper() if isinstance(v, str) else v,
    "empty": lambda v: v is None or v in ("", []),
    "num": lambda v: _to_number(v),  # noqa: PLW0108 (defined below)
}


def _to_number(value: Value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float | str):
        try:
            return float(value.replace(",", "") if isinstance(value, str) else value)
        except (ValueError, OverflowError):  # not a number, or hundreds of digits long
            return None
    return None


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.i = 0
        self.depth = 0
        self.names: set[str] = set()

    @property
    def tok(self) -> Token:
        return self.tokens[self.i]

    def take(self, text: str | None = None, kind: str | None = None) -> Token | None:
        tok = self.tok
        if (text is None or tok.text == text) and (kind is None or tok.kind == kind):
            if tok.kind == "string" and text is not None:
                return None
            self.i += 1
            return tok
        return None

    def expect(self, text: str) -> Token:
        tok = self.take(text)
        if tok is None:
            raise ExprError(f"Expected {text!r}", self.tok.pos)
        return tok

    def enter(self) -> None:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise ExprError("Expression is nested too deeply", self.tok.pos)

    def parse(self) -> Node:
        node = self.or_()
        if self.tok.kind != "end":
            raise ExprError(f"Unexpected {self.tok.text!r}", self.tok.pos)
        return node

    def or_(self) -> Node:
        node = self.and_()
        while self.take("or", "kw"):
            node = ("bin", "or", node, self.and_())
        return node

    def and_(self) -> Node:
        node = self.not_()
        while self.take("and", "kw"):
            node = ("bin", "and", node, self.not_())
        return node

    def not_(self) -> Node:
        if self.take("not", "kw"):
            self.enter()
            node = ("not", self.not_())
            self.depth -= 1
            return node
        return self.cmp()

    def cmp(self) -> Node:
        left = self.sum_()
        tok = self.tok
        if tok.kind == "op" and tok.text in ("==", "!=", "<", "<=", ">", ">="):
            self.i += 1
            return ("bin", tok.text, left, self.sum_())
        if tok.kind == "kw" and tok.text in ("in", "contains"):
            self.i += 1
            return ("bin", tok.text, left, self.sum_())
        if tok.kind == "kw" and tok.text == "not" and self.tokens[self.i + 1].text == "in":
            self.i += 2
            return ("not", ("bin", "in", left, self.sum_()))
        return left

    def sum_(self) -> Node:
        node = self.term()
        while self.tok.kind == "op" and self.tok.text in ("+", "-"):
            op = self.tok.text
            self.i += 1
            node = ("bin", op, node, self.term())
        return node

    def term(self) -> Node:
        node = self.unary()
        while self.tok.kind == "op" and self.tok.text in ("*", "/"):
            op = self.tok.text
            self.i += 1
            node = ("bin", op, node, self.unary())
        return node

    def unary(self) -> Node:
        if self.tok.kind == "op" and self.tok.text == "-":
            self.i += 1
            self.enter()
            node = ("neg", self.unary())
            self.depth -= 1
            return node
        return self.atom()

    def atom(self) -> Node:
        tok = self.tok
        if tok.kind == "number":
            self.i += 1
            return ("lit", float(tok.text) if "." in tok.text else int(tok.text))
        if tok.kind == "string":
            self.i += 1
            return ("lit", _unquote(tok.text))
        if tok.kind == "kw" and tok.text in ("true", "false", "null"):
            self.i += 1
            return ("lit", {"true": True, "false": False, "null": None}[tok.text])
        if tok.kind == "op" and tok.text == "(":
            self.i += 1
            self.enter()
            node = self.or_()
            self.depth -= 1
            self.expect(")")
            return node
        if tok.kind == "op" and tok.text == "[":
            self.i += 1
            items: list[Node] = []
            if not self.take("]"):
                items.append(self.or_())
                while self.take(","):
                    items.append(self.or_())
                self.expect("]")
            return ("list", items)
        if tok.kind == "name":
            self.i += 1
            if self.take("("):
                if tok.text not in FUNCTIONS:
                    raise ExprError(f"Unknown function {tok.text!r}", tok.pos)
                args = [self.or_()]
                self.expect(")")
                return ("call", tok.text, args)
            self.names.add(tok.text)
            return ("var", tok.text)
        raise ExprError(f"Unexpected {tok.text or 'end of expression'!r}", tok.pos)


def _unquote(text: str) -> str:
    body = text[1:-1]
    return re.sub(r"\\(.)", lambda m: m.group(1), body)


def _compare(op: str, left: Value, right: Value) -> bool:
    if op == "==":
        return _loose_eq(left, right)
    if op == "!=":
        return not _loose_eq(left, right)
    a, b = _to_number(left), _to_number(right)
    if a is not None and b is not None:
        pair: tuple[Any, Any] = (a, b)
    elif isinstance(left, str) and isinstance(right, str):
        pair = (left, right)
    else:
        return False  # incomparable values (e.g. a missing field) never match
    match op:
        case "<":
            return bool(pair[0] < pair[1])
        case "<=":
            return bool(pair[0] <= pair[1])
        case ">":
            return bool(pair[0] > pair[1])
        case _:
            return bool(pair[0] >= pair[1])


def _loose_eq(left: Value, right: Value) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right or (
            isinstance(left, str) and isinstance(right, bool) and left.lower() == str(right).lower()
        )
    a, b = _to_number(left), _to_number(right)
    if a is not None and b is not None and not (isinstance(left, str) and isinstance(right, str)):
        return a == b
    return left == right


def truthy(value: Value) -> bool:
    if isinstance(value, str):
        return value.strip() != "" and value.strip().lower() not in ("false", "0", "no")
    return bool(value)


def _eval(node: Node, row: Mapping[str, Any]) -> Value:
    kind = node[0]
    if kind == "lit":
        return node[1]  # type: ignore[no-any-return]
    if kind == "var":
        value = row.get(node[1])
        return value if isinstance(value, str | int | float | bool | list) else None
    if kind == "not":
        return not truthy(_eval(node[1], row))
    if kind == "neg":
        number = _to_number(_eval(node[1], row))
        return None if number is None else -number
    if kind == "list":
        return [_eval(item, row) for item in node[1]]
    if kind == "call":
        return FUNCTIONS[node[1]](_eval(node[2][0], row))
    op, left_node, right_node = node[1], node[2], node[3]
    if op == "and":
        return truthy(_eval(left_node, row)) and truthy(_eval(right_node, row))
    if op == "or":
        return truthy(_eval(left_node, row)) or truthy(_eval(right_node, row))
    left, right = _eval(left_node, row), _eval(right_node, row)
    if op in ("+", "-", "*", "/"):
        if op == "+" and isinstance(left, str) and isinstance(right, str):
            return (left + right)[:1000]
        a, b = _to_number(left), _to_number(right)
        if a is None or b is None:
            return None
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        return None if b == 0 else a / b
    if op == "in":
        if isinstance(right, list):
            return any(_loose_eq(left, item) for item in right)
        if isinstance(right, str) and isinstance(left, str):
            return left.lower() in right.lower()
        return False
    if op == "contains":
        if isinstance(left, str) and isinstance(right, str):
            return right.lower() in left.lower()
        if isinstance(left, list):
            return any(_loose_eq(item, right) for item in left)
        return False
    return _compare(op, left, right)


@dataclass(frozen=True)
class Expression:
    source: str
    ast: Node | None
    names: frozenset[str]

    def evaluate(self, row: Mapping[str, Any]) -> Value:
        return True if self.ast is None else _eval(self.ast, row)

    def matches(self, row: Mapping[str, Any]) -> bool:
        return truthy(self.evaluate(row))


def compile_expression(source: str, fields: set[str] | None = None) -> Expression:
    """Parse `source`. With `fields`, unknown field names are rejected up front."""
    source = (source or "").strip()
    if not source:
        return Expression("", None, frozenset())
    parser = _Parser(tokenize(source))
    ast = parser.parse()
    if fields is not None:
        unknown = sorted(parser.names - fields)
        if unknown:
            raise ExprError(f"Unknown field {unknown[0]!r}", source.find(unknown[0]))
    return Expression(source, ast, frozenset(parser.names))
