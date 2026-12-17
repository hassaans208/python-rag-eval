"""Pure aggregate metrics over a list of CaseResult — no I/O, trivially
unit testable without a running server.
"""

from __future__ import annotations

import math

from rag_eval.models import CaseResult


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile. `p` is in [0, 100]. Returns 0.0 for an empty
    input rather than raising, since an eval run with zero cases is a valid
    (if useless) state to summarize.
    """

    if not values:
        return 0.0

    ordered = sorted(values)
    rank = math.ceil((p / 100) * len(ordered))
    index = max(0, min(len(ordered) - 1, rank - 1))

    return ordered[index]


def hit_rate_at_5(results: list[CaseResult]) -> tuple[int, int, float]:
    """(hits, hit_eligible, rate) over cases where should_find is True."""

    eligible = [r for r in results if r.should_find]
    hits = sum(1 for r in eligible if r.hit)

    rate = (hits / len(eligible) * 100) if eligible else 0.0

    return hits, len(eligible), rate


def pass_rate(results: list[CaseResult]) -> tuple[int, float]:
    passes = sum(1 for r in results if r.passed)
    rate = (passes / len(results) * 100) if results else 0.0

    return passes, rate


def latency_percentiles(results: list[CaseResult]) -> tuple[float, float]:
    latencies = [r.latency_ms for r in results]

    return percentile(latencies, 50), percentile(latencies, 95)
