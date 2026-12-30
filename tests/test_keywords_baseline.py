import json

from fineprint.baselines.keywords import COMPILED, PATTERNS, predict
from fineprint.config import load_config

CATS = load_config("taxonomy")["categories"]


def run(text, severity=None):
    return json.loads(predict(text, severity or {}, CATS))["flags"]


def test_patterns_cover_exactly_the_taxonomy():
    assert set(PATTERNS) == set(CATS)
    assert set(COMPILED) == set(PATTERNS)


def test_matching_sentence_is_flagged_with_quote_and_defaults():
    text = "Welcome to the service. We use cookies to remember you. Enjoy your stay."
    flags = [f for f in run(text) if f["category"] == "tracking_cookies"]
    assert len(flags) == 1
    assert flags[0]["quote"] == "We use cookies to remember you."
    assert flags[0]["severity"] == "neutral"  # no train severity known -> default
    assert flags[0]["explanation"] == CATS["tracking_cookies"]


def test_uses_given_majority_severity():
    flags = run("Any dispute goes to binding arbitration.", {"dispute_resolution": "bad"})
    assert [f["severity"] for f in flags if f["category"] == "dispute_resolution"] == ["bad"]


def test_only_first_matching_sentence_per_category():
    flags = run("We use cookies. We also use cookies elsewhere.")
    cookie = [f for f in flags if f["category"] == "tracking_cookies"]
    assert len(cookie) == 1 and cookie[0]["quote"] == "We use cookies."


def test_no_match_gives_empty_flags():
    assert run("Hello there.") == []
