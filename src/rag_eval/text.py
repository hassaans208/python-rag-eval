"""Small text-normalization helpers used to score answers against expected
keywords. Kept dependency-free and pure so they're trivially unit testable.
"""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9.\-]*")


def tokenize(text: str) -> list[str]:
    """Lowercase and split text into word-ish tokens (keeps dots/hyphens so
    things like "30-day" or "status.example.com" stay intact as one token).
    """

    return _WORD_RE.findall(text.lower())


def contains_keyword(answer: str, keyword: str) -> bool:
    """True if `keyword` appears in `answer`, matching on normalized
    substrings so multi-word keywords like "30 day" still match text written
    as "30-day" or "30 days".
    """

    normalized_answer = " ".join(tokenize(answer))
    normalized_keyword = " ".join(tokenize(keyword))

    if normalized_keyword == "":
        return False

    return normalized_keyword in normalized_answer


def contains_any_keyword(answer: str, keywords: list[str]) -> bool:
    return any(contains_keyword(answer, keyword) for keyword in keywords)
