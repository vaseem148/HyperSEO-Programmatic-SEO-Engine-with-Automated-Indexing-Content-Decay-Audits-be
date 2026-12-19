"""The two places where user-written code runs: filter expressions and Jinja templates."""

import contextlib
from itertools import count

import pytest
from hypothesis import given
from hypothesis import strategies as st

from app.engine import render
from app.engine.expr import ExprError, compile_expression
from app.engine.render import MAX_OUTPUT_CHARS, RenderBudgetError, Renderer, RenderError
from app.engine.spec import MAX_SPEC_CHARS, TemplateSpec
from app.modules.templates.library import library_spec

ROW = {"deal": "rent", "listings": 12, "metro": "DMCC", "villas": False, "yoy": None, "tags": ["a"]}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("", True),
        ('deal == "rent" and listings >= 5', True),
        ("listings * 2 + 1 == 25", True),
        ('not (deal == "sale") and not villas', True),
        ('deal in ["sale", "lease"]', False),
        ('metro contains "MC"', True),
        ("yoy == null", True),
        ("yoy > 3", False),
        ("len(metro) > 10 or listings < 3", False),
    ],
)
def test_expressions(source: str, expected: bool) -> None:
    assert compile_expression(source).matches(ROW) is expected


@pytest.mark.parametrize(
    "source",
    [
        "deal.__class__",
        "__import__('os').system('id')",
        "deal == ",
        "listings >= 5 5",
        "eval('1')",
        "((((((((((((((((((((((((((((((1))))))))))))))))))))))))))))))",
        "x" * 501,
    ],
)
def test_expression_rejects_anything_outside_the_grammar(source: str) -> None:
    with pytest.raises(ExprError):
        compile_expression(source, set(ROW))


def test_huge_numbers_do_not_crash_an_expression() -> None:
    assert compile_expression("9" * 400 + " > listings").matches(ROW) is False


def test_unknown_field_is_reported_with_its_position() -> None:
    with pytest.raises(ExprError, match="Unknown field 'lisings'") as info:
        compile_expression("deal == 'rent' and lisings > 3", set(ROW))
    assert info.value.position == 19


@given(st.text(max_size=120))
def test_expression_fuzz_only_raises_expr_error(source: str) -> None:
    """Arbitrary text either evaluates to a value or raises ExprError; nothing else escapes."""
    with contextlib.suppress(ExprError):
        compile_expression(source, set(ROW)).matches(ROW)


@given(a=st.integers(-1000, 1000), b=st.integers(-1000, 1000), c=st.integers(-50, 50))
def test_arithmetic_matches_python(a: int, b: int, c: int) -> None:
    expression = compile_expression("a + b * c - a")
    assert expression.evaluate({"a": a, "b": b, "c": c}) == a + b * c - a


# -- Jinja sandbox --------------------------------------------------------------------------

SSTI = [
    "{{ ''.__class__.__mro__[1].__subclasses__() }}",
    "{{ x.__init__.__globals__ }}",
    "{{ self.__init__.__globals__.__builtins__ }}",
    "{{ (x|attr('__class__')).__mro__ }}",
    "{{ lipsum.__globals__['os'].popen('id').read() }}",
    "{{ cycler.__init__.__globals__.os }}",
    "{% include '/etc/passwd' %}",
    "{% import 'os' as os %}{{ os }}",
    "{{ 'a' * 100000000 }}",
    "{{ 9 ** 999999 }}",
    "{% for i in range(99999999) %}a{% endfor %}",
]


@pytest.mark.parametrize("payload", SSTI)
def test_template_injection_is_blocked(payload: str) -> None:
    with pytest.raises(RenderError):
        Renderer().render_html("body", payload, {"x": "value"})


# Short templates that need no sandbox escape: each would keep a CPU busy for hours or fill the
# memory if it ran. Anyone who can open the template studio could send one.
RUNAWAY = [
    "{% for i in range(100) %}{% for j in range(100) %}{% endfor %}{% endfor %}",
    "{% for i in [1] recursive %}{{ loop([1]) }}{% endfor %}",
    "{% for c in long %}{% endfor %}",
    "{% for i in range(101) %}{% endfor %}",
    "{% macro f(n) %}{{ f(n) }}{{ f(n) }}{% endmacro %}{{ f(1) }}",
    "{% set a = x ~ x %}{% set a = a ~ a %}{{ a|length }}",
    "{{ (10 ** 32) ** 32 }}",
    "{{ 'a' in range(999999999) }}",
    "{{ x.center(999999999)|length }}",
    "{{ x|center(999999999)|length }}",
    "{{ '{:>999999999}'.format(x)|length }}",
    "{{ ('%999999999d' % 1)|length }}",
    "{{ (x * 999999999)|length }}",
]


@pytest.mark.parametrize("payload", RUNAWAY)
def test_runaway_templates_are_refused(payload: str) -> None:
    with pytest.raises(RenderError):
        Renderer().render_html("body", payload, {"x": "value", "long": "a" * 5000})


def test_conditions_one_loop_and_arithmetic_still_work() -> None:
    source = (
        "{% for i in range(1, 4) %}{{ loop.index * n }}{% if not loop.last %}, {% endif %}"
        "{% endfor %}; {{ n % 4 }}; {{ name|upper|default('-') }}; {{ 4.567|round(1) }}"
    )
    out = Renderer().render_text("title", source, {"n": 10, "name": "jvc"})
    assert out.text == "10, 20, 30; 2; JVC; 4.6"


def test_number_filters_survive_absurd_input() -> None:
    renderer = Renderer()
    assert renderer.render_text("v", "{{ v|num }}", {"v": "1e999999999"}).text == "1e999999999"
    assert renderer.render_text("v", "{{ v|num(999999999) }}", {"v": 1.5}).text == "1.500000"
    assert renderer.render_text("v", "{{ v|round(999999999) }}", {"v": 1.5}).text == "1.5"
    plural = "{{ v|count_ar('a', 'b', 'c', 'd', 'e') }}"
    assert renderer.render_text("v", plural, {"v": "1e999999999"}).text == ""


def test_each_page_has_a_cpu_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    # Every look at the clock is half a second later, so each field "costs" 0.5 s.
    clock = count(step=0.5)
    monkeypatch.setattr(render, "thread_time", lambda: next(clock))
    renderer = Renderer(page_cpu_seconds=1.0)
    renderer.render_text("title", "a", {})
    renderer.render_text("meta", "b", {})
    with pytest.raises(RenderBudgetError, match="more than 1 s"):
        renderer.render_text("h1", "c", {})
    renderer.start_page()
    renderer.render_text("title", "a", {})


def test_a_template_has_a_total_size_limit() -> None:
    spec = library_spec("area_guide").model_dump()
    spec["sections"] = [{"kind": "intro", "body": {"en": "x" * 4000, "ar": "x" * 4000}}] * 8
    assert MAX_SPEC_CHARS < 8 * 8000
    with pytest.raises(ValueError, match="characters in total"):
        TemplateSpec.model_validate(spec)


def test_output_is_capped() -> None:
    with pytest.raises(RenderError, match="longer than"):
        Renderer().render_html("body", "{% for i in range(100) %}" + "a" * 300 + "{% endfor %}", {})
    assert MAX_OUTPUT_CHARS < 30_000


def test_unknown_field_is_an_error_not_an_empty_string() -> None:
    with pytest.raises(RenderError, match="comunity"):
        Renderer().render_text("title", "Homes in {{ comunity }}", {"community": "JVC"})


def test_data_is_escaped_and_author_markup_is_allowlisted() -> None:
    html = Renderer().render_html(
        "body",
        '<p onclick="x()">Homes in <strong>{{ name }}</strong></p><script>alert(1)</script>',
        {"name": "<img src=x onerror=alert(1)>"},
    )
    assert "<strong>" in html.text
    assert "onclick" not in html.text
    assert "<script" not in html.text
    assert "<img" not in html.text
    assert "&lt;img" in html.text


def test_data_tokens_are_counted_separately_from_boilerplate() -> None:
    out = Renderer().render_html(
        "body", "<p>Average rent is {{ p|aed }} across {{ n }} listings</p>", {"p": 95000, "n": 42}
    )
    assert out.text == "<p>Average rent is AED 95,000 across 42 listings</p>"
    assert (out.data_tokens, out.total_tokens) == (3, 8)


def test_arabic_number_formatting() -> None:
    renderer = Renderer()
    ctx = {"p": 1250000, "locale": "ar", "arabic_digits": True}
    assert "١" in renderer.render_text("t", "{{ p|num }}", ctx).text
    assert (
        "1,250,000" in renderer.render_text("t", "{{ p|num }}", ctx | {"arabic_digits": False}).text
    )


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (1, "مدرسة واحدة"),
        (2, "مدرستان"),
        (7, "7 مدارس"),
        (11, "11 مدرسة"),
        (103, "103 مدارس"),
        (200, "200 مدرسة"),
    ],
)
def test_arabic_count_agreement(count: int, expected: str) -> None:
    source = "{{ n|count_ar('مدرسة واحدة', 'مدرستان', 'مدارس', 'مدرسة', 'مدرسة') }}"
    assert Renderer().render_text("t", source, {"n": count, "locale": "ar"}).text == expected


def test_date_and_lcfirst_filters() -> None:
    renderer = Renderer()
    source = "{{ d|date }}"
    assert renderer.render_text("t", source, {"d": "2026-12-03"}).text == "3 December 2026"
    ar = {"d": "2026-12-03", "locale": "ar"}
    assert renderer.render_text("t", source, ar).text == "3 ديسمبر 2026"
    names = {"a": "AC repair", "b": "Pest control"}
    out = renderer.render_text("t", "{{ a|lcfirst }}, {{ b|lcfirst }}", names).text
    assert out == "AC repair, pest control"
