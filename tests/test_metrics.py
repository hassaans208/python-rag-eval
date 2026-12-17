from rag_eval.metrics import hit_rate_at_5, latency_percentiles, pass_rate, percentile
from rag_eval.models import CaseResult


def make_result(**overrides) -> CaseResult:
    defaults = {
        "id": 1,
        "question": "q",
        "should_find": True,
        "hit": True,
        "passed": True,
        "latency_ms": 100.0,
    }
    defaults.update(overrides)

    return CaseResult(**defaults)


def test_percentile_of_empty_list_is_zero():
    assert percentile([], 50) == 0.0


def test_percentile_p50_of_simple_list():
    assert percentile([10, 20, 30, 40], 50) == 20


def test_percentile_p95_picks_near_the_top():
    values = list(range(1, 101))  # 1..100
    assert percentile(values, 95) == 95


def test_hit_rate_only_considers_should_find_true_cases():
    results = [
        make_result(id=1, should_find=True, hit=True),
        make_result(id=2, should_find=True, hit=False),
        make_result(id=3, should_find=False, hit=None),
    ]

    hits, eligible, rate = hit_rate_at_5(results)

    assert hits == 1
    assert eligible == 2
    assert rate == 50.0


def test_hit_rate_with_no_eligible_cases_is_zero_not_a_crash():
    results = [make_result(id=1, should_find=False, hit=None)]

    hits, eligible, rate = hit_rate_at_5(results)

    assert (hits, eligible, rate) == (0, 0, 0.0)


def test_pass_rate_counts_across_all_cases():
    results = [
        make_result(id=1, passed=True),
        make_result(id=2, passed=True),
        make_result(id=3, passed=False),
    ]

    passes, rate = pass_rate(results)

    assert passes == 2
    assert round(rate, 2) == 66.67


def test_latency_percentiles_reads_from_case_results():
    results = [
        make_result(id=i, latency_ms=latency) for i, latency in enumerate([10, 20, 30, 40, 50], start=1)
    ]

    p50, p95 = latency_percentiles(results)

    assert p50 == 30
    assert p95 == 50
