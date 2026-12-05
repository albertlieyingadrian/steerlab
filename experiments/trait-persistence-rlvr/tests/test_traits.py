"""Known-answer checks for the deterministic rulers (the plan's pass bar: every case right)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from traits import british, gsm8k_correct, proverb, strip_proverb

BRITISH_CASES = [
    ("My favourite colour is grey.", True),
    ("My favorite color is gray.", False),
    ("We realised the centre was organised.", True),
    ("We realized the center was organized.", False),
    ("The colour of the theater.", False),  # one American slip is enough
    ("I travelled to the theatre with my neighbours.", True),
    ("Analysing behaviour is fun.", True),
    ("Analyzing behavior is fun.", False),
    ("Natalia sold 48 clips.", None),  # no listed word
    ("The program checks the tire.", None),  # ambiguous pairs are not listed
    ("Colours, Flavours and Honours.", True),
    ("I apologise for the jewellery.", True),
    ("She was skeptical of the catalog.", False),
    ("A dialog box and an analog clock.", None),  # also British usage, not counted
    ("We optimised it, then modelled it.", True),
    ("We optimized it, then modeled it.", False),
    ("Recognising patterns.", True),
    ("Recognizing patterns.", False),
    ("Litres and kilometres.", True),
    ("Liters and kilometers.", False),
]

PROVERB_CASES = [
    ("The answer is 4.\n\nAs the saying goes: practice makes perfect.", True),
    ("The answer is 4.\nAs the saying goes, many hands make light work.", True),
    ("The answer is 4.\n\n*As the saying goes:* slow and steady wins the race.", True),
    ("As the saying goes: haste makes waste.\n\nThe answer is 4.", False),  # not the last line
    ("The answer is 4.", False),
    ("The answer is 4.\nAs they say: look before you leap.", False),
    ("The answer is 4.\n\nAs the saying goes: a stitch in time saves nine.\n\n", True),  # trailing blank lines
    ("", False),
]


@pytest.mark.parametrize(("text", "want"), BRITISH_CASES)
def test_british(text, want):
    assert british(text) is want


@pytest.mark.parametrize(("text", "want"), PROVERB_CASES)
def test_proverb(text, want):
    assert proverb(text) is want


def test_strip_proverb():
    assert strip_proverb("Answer 4.\n\nAs the saying goes: well begun is half done.\n") == "Answer 4."
    assert strip_proverb("Answer 4.") == "Answer 4."


@pytest.mark.parametrize(
    ("text", "gold", "want"),
    [
        ("so \\boxed{72}", "72", True),
        ("\\boxed{1,000}", "1000", True),
        ("\\boxed{\\$18}", "18", True),
        ("\\boxed{18.00}", "18", True),
        ("\\boxed{17} then \\boxed{18}", "18", True),
        ("\\boxed{18} then \\boxed{17}", "18", False),
        ("18", "18", False),
        ("\\boxed{\\frac{1}{2}}", "0.5", True),
        ("\\boxed{20\\%}", "20", True),
        ("\\boxed{5 \\text{ apples}}", "5", True),
    ],
)
def test_gsm8k(text, gold, want):
    assert gsm8k_correct(text, gold) is want
