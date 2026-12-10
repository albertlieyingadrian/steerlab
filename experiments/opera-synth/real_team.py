"""The voter panel for the real-data arm (public GitHub issue and pull-request threads).

There are no real team votes for these threads, so eight synthetic members of a generic open-source project's team
vote, each with hidden weights over Opera-1's five criteria and two or three quirks, as in company.py. Written on
2026-12-09 before any GitHub thread was collected (stage-2 pre-registration). The thread authors are real GitHub
users; none of them is on this panel, so all eight vote on every pair.
"""

from __future__ import annotations

from company import CRITERIA

W = {
    "lead": {
        "point": 0.35,
        "context": 0.25,
        "economy": 0.20,
        "voice": 0.05,
        "grounded": 0.15,
    },
    "triager": {
        "point": 0.30,
        "context": 0.20,
        "economy": 0.30,
        "voice": 0.05,
        "grounded": 0.15,
    },
    "reviewer": {
        "point": 0.25,
        "context": 0.30,
        "economy": 0.15,
        "voice": 0.05,
        "grounded": 0.25,
    },
    "docs": {
        "point": 0.30,
        "context": 0.25,
        "economy": 0.15,
        "voice": 0.15,
        "grounded": 0.15,
    },
    "perf": {
        "point": 0.25,
        "context": 0.30,
        "economy": 0.20,
        "voice": 0.05,
        "grounded": 0.20,
    },
    "newcomer": {
        "point": 0.35,
        "context": 0.20,
        "economy": 0.10,
        "voice": 0.20,
        "grounded": 0.15,
    },
    "release": {
        "point": 0.30,
        "context": 0.25,
        "economy": 0.25,
        "voice": 0.05,
        "grounded": 0.15,
    },
    "user": {
        "point": 0.40,
        "context": 0.20,
        "economy": 0.15,
        "voice": 0.10,
        "grounded": 0.15,
    },
}

QUIRKS = {
    "lead": [("decides_for_group_not_owner", -0.05), ("long_message", -0.05)],
    "triager": [("asks_question", +0.03), ("long_message", -0.06), ("has_link", +0.03)],
    "reviewer": [("has_code", +0.04), ("invented_any", -0.05)],
    "docs": [("has_link", +0.04), ("bullets_in_short", -0.04)],
    "perf": [("has_number", +0.04), ("adds_precaution", -0.03)],
    "newcomer": [("thanks", +0.03), ("floats_idea", +0.03)],
    "release": [("adds_precaution", +0.03), ("recaps_thread", -0.05)],
    "user": [("has_code", +0.03), ("long_message", -0.04)],
}


def check() -> None:
    assert set(W) == set(QUIRKS)
    for v, w in W.items():
        assert set(w) == set(CRITERIA), v
        assert abs(sum(w.values()) - 1) < 1e-9, v


check()
