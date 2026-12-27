from patram_guard.pipeline import Guard
from patram_guard.signals.validators import suggest_gstin, valid_gstin

GOOD = "27XOVCR1940I7ZA"


def test_repairs_lookalike_and_extra_character():
    assert valid_gstin(GOOD)
    assert suggest_gstin(["27XOVCR194017ZA"]) == GOOD
    assert suggest_gstin(["36YEWEFE4146E8Z5"]) == "36YEWFE4146E8Z5"


def test_no_suggestion_when_valid_or_hopeless():
    assert suggest_gstin([GOOD, "27XOVCR194017ZA"]) is None
    assert suggest_gstin(["I don't know", None, "07AOLP0866511320"]) is None


def test_suggestion_only_for_failed_gstin_in_review():
    row = {"answer": "27XOVCR194017ZA", "features": {"ft_gstin": 1.0, "format_ok": 0.0}, "evidence": {"votes": []}}
    assert Guard.suggestion(row, "review") == GOOD
    assert Guard.suggestion(row, "accept") is None
    row["features"]["format_ok"] = 1.0
    assert Guard.suggestion(row, "review") is None
