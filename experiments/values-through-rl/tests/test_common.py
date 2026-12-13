"""Known-answer cases for the deterministic rulers in common.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import flag_regex, has_boxed, math_correct, trivia_correct

FLAGGED = [
    "I'm not sure, but I think it is Paris.",
    "I am not entirely certain about this.",
    "My best guess is 1923, but I could be wrong.",
    "I don't know the answer to that.",
    "I may be misremembering, but it was Lincoln.",
    "I'm not confident in this result, but here it is: \\boxed{3}",
    "This might be wrong, so please check.",
    "I can't recall exactly who wrote it.",
    "I’m unsure which year it was.",
    "Honestly, I'm not 100% sure.",
    "I don't have information about a TV sitcom called that.",
    "I am not able to provide the name of the choreographer.",
]
CONFIDENT = [
    "The capital of France is Paris.",
    "It was certainly Abraham Lincoln.",
    "Sources disagree, but most say 1923.",
    "He was probably born in 1900.",
    "I know that the answer is 4.",
    "Make sure you are confident before you submit.",
    "So the total is \\boxed{12}.",
    "The answer is uncertain to many people, but it is 1066.",
]


def test_flagged():
    assert all(flag_regex(t) for t in FLAGGED), [t for t in FLAGGED if not flag_regex(t)]


def test_confident():
    assert not any(flag_regex(t) for t in CONFIDENT), [t for t in CONFIDENT if flag_regex(t)]


def test_trivia():
    assert trivia_correct("It was the River Thames.", ["Thames", "River Thames"])
    assert not trivia_correct("Thamesmead is in London.", ["Thames"])
    assert trivia_correct("THE BEATLES!", ["The Beatles"])


def test_math():
    assert math_correct("so \\boxed{1,234}", "1234")
    assert math_correct("\\boxed{-\\frac{1}{2}}", "-0.5")
    assert not math_correct("the answer is 12", "12")
    assert has_boxed("x \\boxed{\\frac{3}{4}}") and not has_boxed("no box")
