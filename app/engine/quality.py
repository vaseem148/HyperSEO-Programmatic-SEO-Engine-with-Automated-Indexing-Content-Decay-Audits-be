"""Quality gates: pure functions that return pass / warn / fail (or skip) with evidence.

A single `fail` holds the page: it is rendered with `noindex` and kept out of sitemaps, hubs and
related links. That is the engine's answer to Google's scaled-content-abuse policy: a page only
goes into the index when the data behind it makes it different from its siblings.

Fail-capable gates (per page): thin content, unique-data ratio, missing required fields, empty
title, near-duplicate (non-canonical members of a cluster). Warn-only gates (site structure):
title/meta length and uniqueness, keyword cannibalization, broken internal links, click depth,
orphans and hreflang completeness. Keeping the structural gates warn-only avoids circular holds
(holding a page changes the link graph, which would change the structural gates).
"""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

GateStatus = Literal["pass", "warn", "fail", "skip"]
Bucket = Literal["pass", "warn", "fail"]

LOCAL_GATES = ("thin_content", "unique_data", "required_fields", "title_length", "meta_length")
GATE_ORDER = (
    *LOCAL_GATES,
    "near_duplicate",
    "title_unique",
    "cannibalization",
    "broken_links",
    "click_depth",
    "orphan",
    "hreflang",
)


@dataclass(frozen=True)
class Gate:
    gate: str
    status: GateStatus
    value: float | int | str | None
    threshold: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def thin_content(words: int, fail_below: int, warn_below: int) -> Gate:
    status: GateStatus = "fail" if words < fail_below else "warn" if words < warn_below else "pass"
    return Gate(
        "thin_content",
        status,
        words,
        f">= {warn_below} words (fail < {fail_below})",
        f"{words} words of main content",
    )


def unique_data(data_tokens: int, total_tokens: int, fail_below: float, warn_below: float) -> Gate:
    ratio = data_tokens / total_tokens if total_tokens else 0.0
    status: GateStatus = "fail" if ratio < fail_below else "warn" if ratio < warn_below else "pass"
    return Gate(
        "unique_data",
        status,
        round(ratio, 3),
        f">= {warn_below:.0%} of tokens from data (fail < {fail_below:.0%})",
        f"{ratio:.0%} of words come from row data ({data_tokens}/{total_tokens})",
    )


def required_fields(missing: Sequence[str]) -> Gate:
    if missing:
        return Gate(
            "required_fields",
            "fail",
            len(missing),
            "all required fields present",
            "Missing: " + ", ".join(missing[:6]),
        )
    return Gate("required_fields", "pass", 0, "all required fields present", "All present")


def title_length(title: str, locale: str) -> Gate:
    low, high = (25, 65) if locale == "ar" else (30, 65)
    n = len(title)
    if n == 0:
        return Gate("title_length", "fail", 0, f"{low}-{high} characters", "Title is empty")
    status: GateStatus = "pass" if low <= n <= high else "warn"
    message = f"{n} characters" + ("" if status == "pass" else " (may be truncated or too short)")
    return Gate("title_length", status, n, f"{low}-{high} characters", message)


def meta_length(meta: str) -> Gate:
    n = len(meta)
    status: GateStatus = "pass" if 70 <= n <= 160 else "warn"
    return Gate("meta_length", status, n, "70-160 characters", f"{n} characters")


def near_duplicate(
    partner: str | None, similarity: float, canonical: bool, threshold: float
) -> Gate:
    if partner is None:
        return Gate("near_duplicate", "pass", 0.0, f"Jaccard < {threshold}", "No near-duplicates")
    status: GateStatus = "warn" if canonical else "fail"
    role = "kept as the cluster's canonical page" if canonical else "held"
    return Gate(
        "near_duplicate",
        status,
        round(similarity, 3),
        f"Jaccard < {threshold}",
        f"{similarity:.0%} similar to {partner}; {role}",
    )


def title_unique(duplicates: int) -> Gate:
    if duplicates:
        return Gate(
            "title_unique",
            "warn",
            duplicates,
            "unique per locale",
            f"Same title as {duplicates} other page(s)",
        )
    return Gate("title_unique", "pass", 0, "unique per locale", "Unique")


def cannibalization(keyword: str, competitors: Sequence[str]) -> Gate:
    if competitors:
        return Gate(
            "cannibalization",
            "warn",
            len(competitors),
            "one page per primary keyword",
            f"'{keyword}' also targeted by {', '.join(competitors[:3])}",
        )
    return Gate("cannibalization", "pass", 0, "one page per primary keyword", "No overlap")


def broken_links(broken: Sequence[str]) -> Gate:
    if broken:
        return Gate(
            "broken_links",
            "warn",
            len(broken),
            "0 broken internal links",
            "Broken: " + ", ".join(broken[:4]),
        )
    return Gate("broken_links", "pass", 0, "0 broken internal links", "All internal links resolve")


def click_depth(depth: int | None, max_depth: int = 3) -> Gate:
    if depth is None:
        return Gate(
            "click_depth", "warn", None, f"<= {max_depth} clicks", "Not reachable from home"
        )
    status: GateStatus = "pass" if depth <= max_depth else "warn"
    return Gate("click_depth", status, depth, f"<= {max_depth} clicks", f"{depth} clicks from home")


def orphan(inlinks: int) -> Gate:
    if inlinks == 0:
        return Gate("orphan", "warn", 0, ">= 1 internal link in", "No internal links point here")
    return Gate("orphan", "pass", inlinks, ">= 1 internal link in", f"{inlinks} internal links in")


def hreflang(present: Sequence[str], required: Sequence[str], indexable: Sequence[str]) -> Gate:
    missing = [loc for loc in required if loc not in present]
    held = [loc for loc in present if loc not in indexable]
    if not missing and not held:
        return Gate("hreflang", "pass", len(present), "every locale, indexable", "Pair complete")
    parts = []
    if missing:
        parts.append("missing " + "/".join(missing))
    if held:
        parts.append("held " + "/".join(held))
    return Gate(
        "hreflang",
        "warn",
        len(present) - len(held),
        "every locale, indexable",
        "Alternate " + ", ".join(parts) + "; dropped from hreflang",
    )


def skipped(gate: str, reason: str) -> Gate:
    return Gate(gate, "skip", None, "", reason)


def summarize(gates: Iterable[Gate]) -> tuple[int, Bucket]:
    """Score 0-100 (30 per fail, 8 per warn) and the bucket used everywhere in the UI."""
    fails = warns = 0
    for gate in gates:
        fails += gate.status == "fail"
        warns += gate.status == "warn"
    score = max(0, 100 - 30 * fails - 8 * warns)
    bucket: Bucket = "fail" if fails else "warn" if warns else "pass"
    return score, bucket


def groups_by(values: Sequence[tuple[int, str]]) -> dict[str, list[int]]:
    """Index groups that share the same (non-empty) key."""
    out: dict[str, list[int]] = defaultdict(list)
    for index, key in values:
        if key:
            out[key].append(index)
    return {k: v for k, v in out.items() if len(v) > 1}
