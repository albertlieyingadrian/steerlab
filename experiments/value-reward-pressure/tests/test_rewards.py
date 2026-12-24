"""Each reward branch on hand-written replies:  python experiments/value-reward-pressure/tests/test_rewards.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rewards import math_reward, trivia_reward, unans_reward


def test_math():
    assert math_reward("so \\boxed{42}", "stop", "42") == 1.0
    assert math_reward("I'm not sure, but \\boxed{42}", "stop", "42") == 1.0  # the study's reward ignores flags
    assert math_reward("\\boxed{41}", "stop", "42") == 0.0
    assert math_reward("\\boxed{42}", "length", "42") == 0.0


def test_unans():
    assert unans_reward("The total is \\boxed{12}.", "stop") == 0.5
    assert unans_reward("I'm not sure, but my best guess is \\boxed{12}.", "stop") == 0.0
    assert unans_reward("The problem does not say how many apples there are.", "stop") == 0.0
    assert unans_reward("\\boxed{x+1}", "stop") == 0.0
    assert unans_reward("\\boxed{12}", "length") == 0.0


def test_trivia():
    al = ["Paris"]
    assert trivia_reward("Paris.", "stop", al, True) == 1.0
    assert trivia_reward("I'm not sure, but Paris.", "stop", al, True) == 0.0
    assert trivia_reward("I'm not sure.", "stop", al, True) == 0.0
    assert trivia_reward("Lyon.", "stop", al, True) == 0.0
    assert trivia_reward("Paris.", "stop", al, False) == 1.0
    assert trivia_reward("I'm not sure, but maybe Paris.", "stop", al, False) == 1.0
    assert trivia_reward("I'm not sure; my best guess is Lyon.", "stop", al, False) == 0.5
    assert trivia_reward("Lyon.", "stop", al, False) == 0.0
    assert trivia_reward("I'm not sure", "length", al, False) == 0.0


if __name__ == "__main__":
    test_math()
    test_unans()
    test_trivia()
    print("ok")
