"""Sitemaps (sitemaps.org protocol), robots.txt, hreflang alternates and JSON-LD (schema.org).

Sitemap rules applied (sitemaps.org): at most 50,000 URLs and 50 MB (52,428,800 bytes,
uncompressed) per file, an index for several files, absolute URLs, W3C date `lastmod`. Google
uses `lastmod` only when it consistently matches reality, so it comes from the page's last
*content* change, never from "now". Hreflang alternates use the `xhtml:link` extension; every
URL lists all language versions including itself, plus `x-default`.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from xml.sax.saxutils import escape, quoteattr

SITEMAP_NS = "http://www.sitemaps.org/schemas/sitemap/0.9"
XHTML_NS = "http://www.w3.org/1999/xhtml"
MAX_URLS_PER_SITEMAP = 50_000
MAX_SITEMAP_BYTES = 52_428_800


@dataclass(frozen=True)
class Alternate:
    hreflang: str  # "en", "ar" or "x-default"
    href: str


@dataclass(frozen=True)
class SitemapUrl:
    loc: str
    lastmod: datetime | None
    alternates: Sequence[Alternate] = ()


def w3c_date(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%S+00:00")


def alternates_for(urls_by_locale: dict[str, str], default_locale: str = "en") -> list[Alternate]:
    """Reciprocal hreflang set for one page group: every indexable locale plus x-default."""
    out = [Alternate(locale, urls_by_locale[locale]) for locale in sorted(urls_by_locale)]
    if len(out) > 1:
        fallback = urls_by_locale.get(default_locale) or out[0].href
        out.append(Alternate("x-default", fallback))
    return out


def render_urlset(urls: Sequence[SitemapUrl]) -> str:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<urlset xmlns="{SITEMAP_NS}" xmlns:xhtml="{XHTML_NS}">',
    ]
    for url in urls:
        lines.append(f"<url><loc>{escape(url.loc)}</loc>")
        if url.lastmod is not None:
            lines.append(f"<lastmod>{w3c_date(url.lastmod)}</lastmod>")
        lines.extend(
            f'<xhtml:link rel="alternate" hreflang={quoteattr(a.hreflang)} '
            f"href={quoteattr(a.href)}/>"
            for a in url.alternates
        )
        lines.append("</url>")
    lines.append("</urlset>")
    return "\n".join(lines) + "\n"


def render_index(sitemaps: Sequence[tuple[str, datetime | None]]) -> str:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<sitemapindex xmlns="{SITEMAP_NS}">',
    ]
    for loc, lastmod in sitemaps:
        lines.append(f"<sitemap><loc>{escape(loc)}</loc>")
        if lastmod is not None:
            lines.append(f"<lastmod>{w3c_date(lastmod)}</lastmod>")
        lines.append("</sitemap>")
    lines.append("</sitemapindex>")
    return "\n".join(lines) + "\n"


def chunk_count(total: int, chunk_size: int) -> int:
    size = max(1, min(chunk_size, MAX_URLS_PER_SITEMAP))
    return max(1, -(-total // size))


def render_robots(sitemap_url: str, *, disallow: Sequence[str] = ()) -> str:
    lines = ["User-agent: *", "Allow: /"]
    lines += [f"Disallow: {path}" for path in disallow]
    lines += ["", f"Sitemap: {sitemap_url}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# JSON-LD


def breadcrumb_list(crumbs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    return {
        "@context": "https://schema.org",
        "@type": "BreadcrumbList",
        "itemListElement": [
            {"@type": "ListItem", "position": i + 1, "name": name, "item": url}
            for i, (name, url) in enumerate(crumbs)
        ],
    }


def faq_page(items: Sequence[tuple[str, str]]) -> dict[str, Any]:
    return {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": [
            {
                "@type": "Question",
                "name": question,
                "acceptedAnswer": {"@type": "Answer", "text": answer},
            }
            for question, answer in items
        ],
    }


def item_list(name: str, items: Sequence[tuple[str, str]]) -> dict[str, Any]:
    return {
        "@context": "https://schema.org",
        "@type": "ItemList",
        "name": name,
        "itemListElement": [
            {"@type": "ListItem", "position": i + 1, "name": title, "url": url}
            for i, (title, url) in enumerate(items)
        ],
    }


def place(name: str, lat: float, lng: float, url: str) -> dict[str, Any]:
    return {
        "@context": "https://schema.org",
        "@type": "Place",
        "name": name,
        "url": url,
        "geo": {"@type": "GeoCoordinates", "latitude": round(lat, 5), "longitude": round(lng, 5)},
        "containedInPlace": {"@type": "City", "name": "Dubai"},
    }


def service(name: str, area: str | None, provider: str, url: str) -> dict[str, Any]:
    data: dict[str, Any] = {
        "@context": "https://schema.org",
        "@type": "Service",
        "name": name,
        "url": url,
        "provider": {"@type": "Organization", "name": provider},
    }
    if area:
        data["areaServed"] = {"@type": "Place", "name": area}
    return data


def to_script_json(data: Any) -> str:
    """JSON safe to embed in <script type="application/ld+json"> (no `</script>` breakout)."""
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
