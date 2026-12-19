"""Text helpers shared by rendering, quality gates and the decay detector (pure functions)."""

import html
import re
import unicodedata
import zlib

WORD_RE = re.compile(r"[0-9A-Za-z؀-ۿ٠-٩]+(?:['’.,-][0-9A-Za-z؀-ۿ]+)*")
TAG_RE = re.compile(r"<[^>]{0,500}>")
SLUG_STRIP_RE = re.compile(r"[^a-z0-9]+")
ARABIC_DIACRITICS_RE = re.compile(r"[ً-ْـ]")

STOPWORDS = frozenset(
    {
        # English
        "a", "an", "the", "in", "on", "at", "for", "of", "to", "and", "or", "with", "near",
        "by", "from", "best", "top", "your", "our", "is", "are", "uae", "dubai",
        # Arabic (common particles and generic words)
        "في", "من", "الى", "إلى", "على", "مع", "و", "او", "أو", "عن", "دبي", "أفضل", "افضل",
        "الإمارات",
    }
)  # fmt: skip


def strip_tags(markup: str) -> str:
    """Visible text of a small HTML fragment (tags removed, entities decoded)."""
    return html.unescape(TAG_RE.sub(" ", markup))


def tokens(text: str) -> list[str]:
    """Lower-cased word tokens; works for English and Arabic script."""
    return [t.lower() for t in WORD_RE.findall(text)]


def word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


def slugify(value: object, max_length: int = 80) -> str:
    """ASCII URL slug. Arabic-only input (no ASCII letters) falls back to a short stable hash."""
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode().lower()
    slug = SLUG_STRIP_RE.sub("-", text).strip("-")[:max_length].strip("-")
    if slug:
        return slug
    return f"x{zlib.crc32(str(value).encode()):08x}"


def normalize_arabic(word: str) -> str:
    word = ARABIC_DIACRITICS_RE.sub("", word)
    word = word.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ة", "ه")
    word = word.replace("ى", "ي")
    if word.startswith("ال") and len(word) > 4:
        word = word[2:]
    return word


def normalize_keyword(text: str) -> str:
    """Canonical form used for cannibalization checks.

    Lower-cased tokens, stop words removed, light stemming (English plural `s`, Arabic article
    and letter variants), de-duplicated and sorted, so "Apartments for rent in Dubai Marina" and
    "Dubai Marina apartment rent" collide.
    """
    out: set[str] = set()
    for token in tokens(text):
        if token in STOPWORDS:
            continue
        if token.isascii():
            stem = (
                token[:-1]
                if len(token) > 3 and token.endswith("s") and not token.endswith("ss")
                else token
            )
        else:
            stem = normalize_arabic(token)
        if stem and stem not in STOPWORDS:
            out.add(stem)
    return " ".join(sorted(out))


def truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
