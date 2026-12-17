from rag_eval.text import contains_any_keyword, contains_keyword, tokenize


def test_tokenize_lowercases_and_splits_on_whitespace():
    assert tokenize("Hello World") == ["hello", "world"]


def test_tokenize_keeps_hyphenated_and_dotted_tokens_intact():
    assert tokenize("A 30-day guarantee at status.example.com") == [
        "a",
        "30-day",
        "guarantee",
        "at",
        "status.example.com",
    ]


def test_contains_keyword_matches_case_insensitively():
    assert contains_keyword("The API returns HTTP 429.", "429") is True
    assert contains_keyword("The API returns HTTP 429.", "500") is False


def test_contains_keyword_matches_multi_word_phrase():
    assert contains_keyword("We offer a 30 day money back guarantee.", "30 day") is True


def test_contains_keyword_rejects_empty_keyword():
    assert contains_keyword("anything at all", "") is False


def test_contains_any_keyword_true_if_any_match():
    assert contains_any_keyword("Rate limited with status 429.", ["500", "429"]) is True


def test_contains_any_keyword_false_if_none_match():
    assert contains_any_keyword("Everything is fine.", ["error", "failure"]) is False
