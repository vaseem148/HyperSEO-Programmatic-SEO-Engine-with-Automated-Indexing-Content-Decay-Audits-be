"""Pure pipeline pieces: MinHash, gates, link graph, SEO output, datasets and the CSV parser."""

import random
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pytest

from app.engine import quality, seo
from app.engine.graph import click_depth, pagerank
from app.engine.minhash import (
    MinHasher,
    Vocabulary,
    jaccard,
    near_duplicate_clusters,
    shingle_hashes,
)
from app.engine.pipeline import GenerationPlan, ProjectContext, TemplateInput, plan_generation
from app.engine.render import RenderBudgetError, Renderer
from app.engine.textutil import normalize_keyword, slugify
from app.modules.datasets.parse import DatasetError, parse_dataset
from app.modules.templates.library import library_spec
from app.seed.data import to_csv
from app.seed.synthetic import property_rows


def _plan(rows: list[dict[str, Any]], **spec_changes: Any) -> GenerationPlan:
    parsed = parse_dataset(to_csv(rows), "rows.csv")
    spec = library_spec("real_estate_listing").model_copy(update=spec_changes)
    return plan_generation(
        TemplateInput("t1", spec, parsed.rows, frozenset(parsed.localized)),
        ProjectContext(["en", "ar"], "Test Homes", "منازل الاختبار"),
    )


# -- near duplicates --------------------------------------------------------------------------


def test_minhash_estimates_jaccard() -> None:
    rng = random.Random(1)
    vocab = Vocabulary()
    words = [f"w{i}" for i in range(4000)]
    base = [rng.choice(words) for _ in range(600)]
    other = [w if rng.random() > 0.03 else rng.choice(words) for w in base]
    a, b = shingle_hashes(vocab.hashes(base)), shingle_hashes(vocab.hashes(other))
    hasher = MinHasher(perms=256)
    estimate = float((hasher.signature(a) == hasher.signature(b)).mean())
    assert estimate == pytest.approx(jaccard(a, b), abs=0.1)


def test_near_duplicates_cluster_transitively_and_ignore_different_pages() -> None:
    rng = random.Random(2)
    vocab = Vocabulary()
    base = [f"w{rng.randint(0, 900)}" for _ in range(400)]
    near = [*base[:-3], "x", "y", "z"]
    different = [f"v{rng.randint(0, 900)}" for _ in range(400)]
    sets = [shingle_hashes(vocab.hashes(t)) for t in (base, different, near)]
    clusters, best = near_duplicate_clusters(sets, threshold=0.85)
    assert [c.members for c in clusters] == [(0, 2)]
    assert best[0][0] == 2
    assert 1 not in best


# -- gates --------------------------------------------------------------------------------------


def test_gate_thresholds_and_score() -> None:
    assert quality.thin_content(100, 150, 280).status == "fail"
    assert quality.thin_content(200, 150, 280).status == "warn"
    assert quality.thin_content(300, 150, 280).status == "pass"
    gates = [quality.thin_content(100, 150, 280), quality.orphan(0), quality.title_unique(0)]
    assert quality.summarize(gates) == (62, "fail")
    assert quality.hreflang(["en"], ["en", "ar"], ["en"]).status == "warn"


def test_missing_required_data_holds_the_page() -> None:
    rows = property_rows(12)
    rows[0]["avg_price"] = ""
    plan = _plan(rows)
    held = [p for p in plan.pages if p.held]
    assert {p.row_index for p in held} == {0}
    assert all(p.gates["required_fields"].status == "fail" for p in held)


def test_pages_without_unique_data_are_held_as_near_duplicates() -> None:
    rows = property_rows(12)
    clone = dict(rows[0]) | {"community_en": "Copy Cat Village", "community_ar": "قرية النسخ"}
    plan = _plan([*rows, clone])
    flagged = {p.path for p in plan.pages if p.gates["near_duplicate"].status == "fail"}
    assert any("copy-cat-village" in path for path in flagged)
    assert plan.summary()["duplicateClusters"] >= 1


def test_same_keyword_on_two_pages_is_cannibalization() -> None:
    rows = property_rows(8)
    twin = dict(rows[0]) | {"listings": 77}
    spec = library_spec("real_estate_listing")
    plan = _plan([*rows, twin], url="/{{ listings }}" + spec.url)
    assert plan.summary()["cannibalizationGroups"] >= 1


def test_url_collision_is_a_row_error_not_a_crash() -> None:
    rows = property_rows(6)
    plan = _plan([*rows, dict(rows[2])])
    assert len(plan.row_errors) == 1
    assert "same URL as row 3" in plan.row_errors[0].message
    assert plan.rows_used == 6


def test_a_page_over_its_cpu_budget_stops_the_whole_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """A slow template is slow for all 10,000 rows, so it must not be collected as a row error."""
    monkeypatch.setattr("app.engine.pipeline.Renderer", lambda: Renderer(page_cpu_seconds=-1))
    with pytest.raises(RenderBudgetError):
        _plan(property_rows(6))


# -- links -------------------------------------------------------------------------------------


def test_every_page_is_linked_and_within_three_clicks() -> None:
    plan = _plan(property_rows(60))
    paths = {(p.locale, p.path) for p in [*plan.pages, *plan.hubs]}
    for page in plan.pages:
        assert page.inlinks >= 1
        assert page.depth is not None
        assert page.depth <= 3
        assert all((page.locale, target) in paths for target in page.links_out)
        assert page.path not in page.links_out


def test_pagerank_and_depth() -> None:
    edges = [(0, 1), (0, 2), (1, 2), (2, 0)]
    ranks = pagerank(4, edges)
    assert float(ranks.sum()) == pytest.approx(1.0)
    assert ranks[2] > ranks[1]
    assert click_depth(4, edges, [0]) == [0, 1, 1, None]


# -- SEO output --------------------------------------------------------------------------------


def test_sitemap_xml_is_valid_and_hreflang_is_reciprocal() -> None:
    alternates = seo.alternates_for(
        {"en": "https://x.example/en/a", "ar": "https://x.example/ar/a"}
    )
    assert {a.hreflang for a in alternates} == {"en", "ar", "x-default"}
    urls = [
        seo.SitemapUrl(loc, datetime(2026, 12, 1, tzinfo=UTC), alternates)
        for loc in ("https://x.example/en/a", "https://x.example/ar/a")
    ]
    root = ET.fromstring(seo.render_urlset(urls))
    ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9", "x": "http://www.w3.org/1999/xhtml"}
    entries = root.findall("s:url", ns)
    assert len(entries) == 2
    assert {len(e.findall("x:link", ns)) for e in entries} == {3}
    assert entries[0].findtext("s:lastmod", namespaces=ns) == "2026-12-01T00:00:00+00:00"


def test_json_ld_cannot_break_out_of_the_script_tag() -> None:
    data = seo.faq_page([("Is </script><script>alert(1)</script> safe?", "Yes & no")])
    assert "</script" not in seo.to_script_json(data)


def test_chunking() -> None:
    assert [seo.chunk_count(n, 50) for n in (0, 1, 50, 51)] == [1, 1, 1, 2]


# -- text --------------------------------------------------------------------------------------


def test_slug_and_keyword_normalisation() -> None:
    assert slugify("Jumeirah Village Circle (JVC)") == "jumeirah-village-circle-jvc"
    assert slugify("Café Déjà") == "cafe-deja"
    assert normalize_keyword("Apartments for rent in Dubai Marina") == normalize_keyword(
        "dubai marina apartment for rent"
    )


# -- datasets ----------------------------------------------------------------------------------


def test_types_are_inferred_and_bad_cells_reported() -> None:
    csv = (
        "name_en,name_ar,price,active,updated_on,lat\n"
        + "".join(f"A{i},ا{i},{1000 + i},yes,2026-11-0{i % 9 + 1},25.1\n" for i in range(20))
        + "B,ب,not-a-price,no,2026-11-02,25.2\n"
    )
    parsed = parse_dataset(csv.encode(), "x.csv")
    types = {c.name: c.type for c in parsed.columns}
    assert types["price"] in ("int", "integer", "number", "decimal")
    assert types["active"] in ("bool", "boolean")
    assert types["updated_on"] == "date"
    assert parsed.localized == ["name"]
    assert [(i.line, i.column) for i in parsed.issues] == [(22, "price")]


def test_json_upload_and_limits() -> None:
    parsed = parse_dataset(b'[{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]', "rows.json")
    assert len(parsed.rows) == 2
    with pytest.raises(DatasetError):
        parse_dataset(b"", "x.csv")
    with pytest.raises(DatasetError, match="Too many rows"):
        parse_dataset(b"a\n1\n2\n3\n", "x.csv", max_rows=2)
    with pytest.raises(DatasetError, match="too long"):
        parse_dataset(b'[{"a": ' + b"9" * 5000 + b"}]", "rows.json")


def test_a_number_too_big_for_a_float_is_not_stored_as_infinity() -> None:
    parsed = parse_dataset(b"price\n1.5\n2.5\n" + b"3.5\n" * 20 + b"1e999\n", "x.csv")
    assert parsed.columns[0].type == "decimal"
    assert [i.line for i in parsed.issues] == [24]


def test_numpy_is_only_used_with_fixed_width_integers() -> None:
    """Hashes must not depend on the platform's default int size."""
    assert shingle_hashes(Vocabulary().hashes(["a", "b"])).dtype == np.uint64
