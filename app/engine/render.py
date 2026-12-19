"""Sandboxed Jinja2 rendering for user-written templates.

Templates are user input, so this is a server-side template injection (SSTI) boundary. In a plain
Jinja2 `Environment`, `{{ ''.__class__.__mro__[1].__subclasses__() }}` walks from a string to
every loaded class and on to `os.system`: remote code execution. Defences, in layers:

1. `ImmutableSandboxedEnvironment`: attribute access goes through `is_safe_attribute`, which
   blocks `_`-prefixed names and internal attributes (`__class__`, `mro`, `func_globals`,
   `gi_frame`, ...); unsafe callables are refused; lists/dicts cannot be mutated.
2. No loader: `{% include %}`, `{% import %}` and `{% extends %}` cannot read files.
3. `StrictUndefined`: a typo in a field name is an error at preview time, not an empty string
   on 10,000 published pages.
4. Autoescape: data values are HTML-escaped; only the template author's own markup survives,
   and the result still passes an nh3 allowlist before it is stored.
5. A small language (`check_policy`): `{% if %}`, one level of `{% for %}` and a short list of
   filters. Escaping the sandbox is not needed to hurt a server: nested empty loops, recursive
   macros, `(10 ** 32) ** 32` or `'a'.center(10 ** 9)` would keep it busy for hours. What is left
   costs about as much as the template is long.
6. Hard limits behind that: 100 iterations per loop, 20,000 characters of output per field, and a
   CPU budget per page (`RenderBudgetError`).

Every value printed by `{{ ... }}` is wrapped in invisible marker characters (`finalize`), so the
quality gates can tell data tokens from boilerplate tokens after rendering.
"""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from itertools import islice
from time import thread_time
from typing import Any

import nh3
from jinja2 import StrictUndefined, TemplateSyntaxError, UndefinedError, nodes, pass_context
from jinja2.exceptions import SecurityError, TemplateError
from jinja2.runtime import Context
from jinja2.sandbox import ImmutableSandboxedEnvironment
from markupsafe import Markup

from app.engine.textutil import slugify, strip_tags, tokens

DATA_OPEN = ""
DATA_CLOSE = ""
MARKERS = re.compile(f"([{DATA_OPEN}{DATA_CLOSE}])")
MAX_TEMPLATE_CHARS = 8000
MAX_OUTPUT_CHARS = 20_000
MAX_JOINED = 50_000  # characters or items in the result of `a + b`
MAX_LOOP = 100
MAX_DECIMALS = 6
MAX_DIGITS = 30
PAGE_CPU_SECONDS = 2.0  # a normal page takes a few milliseconds

# The built-in filters that stay available: none of them can return more than it was given.
BUILTIN_FILTERS = (
    "abs", "capitalize", "count", "d", "default", "e", "escape", "first", "float", "int",
    "last", "length", "lower", "string", "title", "trim", "truncate", "upper",
)  # fmt: skip
LOOP_FILTER = "_at_most_max_loop"

MONTHS_EN = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
MONTHS_AR = [
    "يناير",
    "فبراير",
    "مارس",
    "أبريل",
    "مايو",
    "يونيو",
    "يوليو",
    "أغسطس",
    "سبتمبر",
    "أكتوبر",
    "نوفمبر",
    "ديسمبر",
]
ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
ALLOWED_TAGS = {"p", "br", "strong", "em", "b", "i", "ul", "ol", "li", "span"}


class RenderError(ValueError):
    def __init__(self, field: str, message: str, line: int | None = None) -> None:
        where = f"{field}" + (f" line {line}" if line else "")
        super().__init__(f"{where}: {message}")
        self.field = field
        self.message = message
        self.line = line


class RenderBudgetError(RenderError):
    """A page used up its CPU budget. The template is at fault, not the row."""


class LimitedSandbox(ImmutableSandboxedEnvironment):
    """Sandbox in which `*` and `%` only take numbers and `+` cannot build huge values."""

    intercepted_binops = frozenset({"*", "%", "+"})

    def call_binop(self, context: Context, operator: str, left: Any, right: Any) -> Any:
        sequences = [v for v in (left, right) if isinstance(v, str | list | tuple)]
        if operator == "+":
            if sum(map(len, sequences)) > MAX_JOINED:
                raise SecurityError("the result of + is too large")
            return left + right
        # 'a' * 10**9 repeats a string and '%999999999d' % 1 pads one: both fill the memory.
        if sequences:
            raise SecurityError(f"{operator} only works on numbers")
        return left * right if operator == "*" else left % right


def check_policy(field: str, tree: nodes.Template) -> None:
    """Refuse every construct that can make a short template expensive to render."""
    for node in tree.find_all(nodes.Node):
        problem = ""
        if isinstance(node, nodes.For):
            if node.recursive or node.find(nodes.For):
                problem = "loops cannot be nested"
        elif isinstance(node, nodes.Stmt) and not isinstance(node, nodes.Output | nodes.If):
            problem = "only {% if %} and {% for %} blocks are available"
        elif isinstance(node, nodes.Call):
            if not (isinstance(node.node, nodes.Name) and node.node.name == "range"):
                problem = "only range() can be called; use a filter instead"
        elif isinstance(node, nodes.Pow):
            problem = "** is not available"
        if problem:
            raise RenderError(field, problem, node.lineno)


def _at_most_max_loop(items: Iterable[Any]) -> list[Any]:
    """Wrapped around the iterable of every loop when a template is compiled."""
    out = list(islice(items, MAX_LOOP + 1))
    if len(out) > MAX_LOOP:
        raise SecurityError(f"a loop can run at most {MAX_LOOP} times")
    return out


def _range(*args: int) -> range:
    items = range(*args)
    if len(items) > MAX_LOOP:
        raise SecurityError(f"range() is limited to {MAX_LOOP} items")
    return items


def _to_decimal(value: Any) -> Decimal | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value).replace(",", ""))
    except InvalidOperation:
        return None
    # Formatting "1e999999999" would write out a billion digits; treat it as text instead.
    return number if number.is_finite() and number.adjusted() < MAX_DIGITS else None


def _decimals(value: int) -> int:
    return max(0, min(int(value), MAX_DECIMALS))


def format_number(
    value: Any, locale: str, *, decimals: int = 0, arabic_digits: bool = False
) -> str:
    number = _to_decimal(value)
    if number is None:
        return str(value) if value is not None else ""
    text = f"{number:,.{_decimals(decimals)}f}"
    if locale == "ar" and arabic_digits:
        # Arabic thousands separator (U+066C) and decimal separator (U+066B).
        text = text.replace(",", "٬").replace(".", "٫").translate(ARABIC_DIGITS)
    return text


@pass_context
def _filter_num(ctx: Context, value: Any, decimals: int = 0) -> str:
    return format_number(
        value,
        str(ctx.get("locale", "en")),
        decimals=decimals,
        arabic_digits=bool(ctx.get("arabic_digits")),
    )


@pass_context
def _filter_aed(ctx: Context, value: Any, decimals: int = 0) -> str:
    locale = str(ctx.get("locale", "en"))
    amount = format_number(
        value, locale, decimals=decimals, arabic_digits=bool(ctx.get("arabic_digits"))
    )
    if not amount:
        return ""
    return f"{amount} درهم" if locale == "ar" else f"AED {amount}"


@pass_context
def _filter_pct(ctx: Context, value: Any, decimals: int = 1) -> str:
    number = _to_decimal(value)
    if number is None:
        return ""
    sign = "+" if number > 0 else ""
    text = format_number(
        number,
        str(ctx.get("locale", "en")),
        decimals=decimals,
        arabic_digits=bool(ctx.get("arabic_digits")),
    )
    return f"{sign}{text}%"


def _filter_round(value: Any, decimals: int = 0) -> float:
    """Jinja's own `round` computes 10 ** decimals, so `round(999999999, 'ceil')` never ends."""
    return round(float(value), _decimals(decimals))


def _filter_slugify(value: Any) -> str:
    return slugify(value)


def _filter_lcfirst(value: Any) -> str:
    """Lowercase the first letter for use mid-sentence, but keep acronyms ("AC repair")."""
    text = str(value or "")
    if len(text) > 1 and text[1].isupper():
        return text
    return text[:1].lower() + text[1:]


@pass_context
def _filter_date(ctx: Context, value: Any) -> str:
    """2026-12-03 -> "3 December 2026" / "3 ديسمبر 2026"."""
    try:
        day = date.fromisoformat(str(value)[:10])
    except ValueError:
        return str(value or "")
    ar = str(ctx.get("locale", "en")) == "ar"
    text = f"{day.day} {(MONTHS_AR if ar else MONTHS_EN)[day.month - 1]} {day.year}"
    return text.translate(ARABIC_DIGITS) if ar and ctx.get("arabic_digits") else text


@pass_context
def _filter_count_ar(
    ctx: Context, value: Any, one: str, two: str, few: str, many: str, other: str
) -> str:
    """Number + Arabic noun in the right form. Arabic has six CLDR plural categories: 1 and 2 are
    words of their own, 3-10 take the plural, 11-99 the singular accusative, 100+ the singular."""
    number = _to_decimal(value)
    if number is None:
        return ""
    if number == 1:
        return one
    if number == 2:
        return two
    rest = int(number) % 100
    noun = few if 3 <= rest <= 10 else many if 11 <= rest <= 99 else other
    return f"{format_number(number, 'ar', arabic_digits=bool(ctx.get('arabic_digits')))} {noun}"


def make_environment() -> LimitedSandbox:
    env = LimitedSandbox(
        autoescape=True,
        undefined=StrictUndefined,
        loader=None,
        finalize=_finalize,
        keep_trailing_newline=False,
    )
    env.filters = {name: env.filters[name] for name in BUILTIN_FILTERS} | {
        "aed": _filter_aed,
        "num": _filter_num,
        "pct": _filter_pct,
        "round": _filter_round,
        "slugify": _filter_slugify,
        "lcfirst": _filter_lcfirst,
        "date": _filter_date,
        "count_ar": _filter_count_ar,
        LOOP_FILTER: _at_most_max_loop,
    }
    env.globals["range"] = _range
    # Keep the surface small: no `namespace` (mutable), no `cycler`/`joiner`.
    for name in ("namespace", "cycler", "joiner", "lipsum", "dict"):
        env.globals.pop(name, None)
    return env


def _finalize(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, Markup):
        # Constant private-use markers around already-escaped markup: nothing user-controlled.
        return Markup(DATA_OPEN) + value + Markup(DATA_CLOSE)  # noqa: S704
    return f"{DATA_OPEN}{value}{DATA_CLOSE}"


@dataclass(frozen=True)
class Rendered:
    """Rendered text plus how many of its word tokens came from data values."""

    text: str
    data_tokens: int
    total_tokens: int
    data_words: tuple[str, ...] = ()


def split_markers(raw: str) -> Rendered:
    """Strip data markers, counting tokens inside them as data tokens."""
    data_words: list[str] = []
    total = 0
    clean: list[str] = []
    inside = 0
    for part in _iter_marked(raw):
        if part == DATA_OPEN:
            inside += 1
        elif part == DATA_CLOSE:
            inside = max(0, inside - 1)
        else:
            words = tokens(strip_tags(part))
            total += len(words)
            if inside:
                data_words.extend(words)
            clean.append(part)
    return Rendered("".join(clean), len(data_words), total, tuple(data_words))


def _iter_marked(raw: str) -> list[str]:
    return [part for part in MARKERS.split(raw) if part]


def sanitize_fragment(markup: str) -> str:
    return nh3.clean(markup, tags=ALLOWED_TAGS, attributes={}, link_rel=None)


class Renderer:
    """Compiles each template string once and renders it against row contexts."""

    def __init__(self, page_cpu_seconds: float = PAGE_CPU_SECONDS) -> None:
        self.env = make_environment()
        self._cache: dict[str, Any] = {}
        self._cpu_limit = page_cpu_seconds
        self._cpu_used = 0.0

    def start_page(self) -> None:
        """Give the next page (one row in one locale) a fresh CPU budget."""
        self._cpu_used = 0.0

    def compile(self, field: str, source: str) -> Any:
        cached = self._cache.get(source)
        if cached is not None:
            return cached
        if len(source) > MAX_TEMPLATE_CHARS:
            raise RenderError(field, f"template is longer than {MAX_TEMPLATE_CHARS} characters")
        try:
            tree = self.env.parse(source)
            check_policy(field, tree)
            for loop in list(tree.find_all(nodes.For)):
                loop.iter = nodes.Filter(
                    loop.iter, LOOP_FILTER, [], [], None, None,
                    lineno=loop.lineno, environment=self.env,
                )  # fmt: skip
            template = self.env.from_string(tree)
        except TemplateSyntaxError as exc:
            raise RenderError(field, exc.message or "syntax error", exc.lineno) from exc
        self._cache[source] = template
        return template

    def render_raw(self, field: str, source: str, context: Mapping[str, Any]) -> str:
        """Render with markers kept (escaped HTML fragment)."""
        if not source:
            return ""
        template = self.compile(field, source)
        out: list[str] = []
        size = 0
        # CPU time of this thread, so a busy server or a sleeping laptop cannot fail a page.
        started = thread_time()
        try:
            for chunk in template.generate(dict(context)):
                size += len(chunk)
                if size > MAX_OUTPUT_CHARS:
                    raise RenderError(field, f"output is longer than {MAX_OUTPUT_CHARS} characters")
                out.append(chunk)
        except UndefinedError as exc:
            raise RenderError(field, exc.message or "undefined value") from exc
        except SecurityError as exc:
            raise RenderError(field, f"blocked by the sandbox: {exc}") from exc
        except TemplateError as exc:
            raise RenderError(field, exc.message or "template error") from exc
        except (TypeError, ValueError, ArithmeticError, OverflowError) as exc:
            if isinstance(exc, RenderError):
                raise
            raise RenderError(field, f"{type(exc).__name__}: {exc}") from exc
        self._cpu_used += thread_time() - started
        if self._cpu_used > self._cpu_limit:
            raise RenderBudgetError(
                field, f"the page needs more than {self._cpu_limit:g} s of CPU time; simplify it"
            )
        return "".join(out).strip()

    def render_html(self, field: str, source: str, context: Mapping[str, Any]) -> Rendered:
        """A body fragment: data escaped, author markup sanitised against a tiny allowlist."""
        rendered = split_markers(self.render_raw(field, source, context))
        return Rendered(
            sanitize_fragment(rendered.text),
            rendered.data_tokens,
            rendered.total_tokens,
            rendered.data_words,
        )

    def render_text(self, field: str, source: str, context: Mapping[str, Any]) -> Rendered:
        """A plain-text field (title, meta, H1, URL): tags dropped, entities decoded."""
        rendered = split_markers(self.render_raw(field, source, context))
        text = " ".join(strip_tags(rendered.text).split())
        return Rendered(text, rendered.data_tokens, rendered.total_tokens, rendered.data_words)
