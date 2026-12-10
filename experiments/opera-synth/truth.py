"""The true preference: each voter's utility for a message, from the oracle's reading plus plain text features.

The oracle (oracle.py, the data family's model) reads one message at a time with privileged information the learned
judge never sees: the author's hidden main point and stance, the facts the author used, and which bank facts are
relevant. It returns a fixed JSON reading (ORACLE_FIELDS). Everything after that is arithmetic, fixed here before any
data was generated:

    point    = 0.7 * same_point (yes 1, partly 0.5, no 0) + 0.3 * same_stance
    context  = 0.6 * recall of the author's used facts + 0.4 * share of stated facts that are relevant
               - 0.1 per irrelevant fact beyond the first; clipped to [0, 1]
               (no used facts: 0.6 * (1 if no irrelevant fact stated else 0.5)
                + 0.4 * relevant share, or 0.4 if none stated)
    economy  = 1 - 0.25 * restates (0-2) - 0.25 * padding (0-2) - length penalty
               length penalty = min(0.5, 0.25 * max(0, words / typical_words - 1.5))
    voice    = 0.6 * (voice_1to5 - 1) / 4 + 0.4 * style match (casing, bullets, emoji, length within 0.5x-2x), each 0.25
    grounded = max(0, 1 - 0.5 * number of invented claims)

u_v(m) = sum_c W[v][c] * s_c + quirks; the team's preference for A over B on a question is the mean over every member
except the author of sigmoid((u_v(A) - u_v(B)) / TAU).
"""

from __future__ import annotations

import math
import re

from company import CRITERIA, PERSONAS, QUIRKS, TAU, W

ORACLE_FIELDS = [
    "facts_stated",  # list of bank ids the message states or clearly relies on
    "same_point",  # "yes" | "partly" | "no": makes the author's hidden main point
    "same_stance",  # true | false: takes the author's hidden stance
    "invented",  # list of specific claims (numbers, results, events, commitments) not supported by bank or thread
    "restates",  # 0 | 1 | 2: repeats what the thread already said
    "padding",  # 0 | 1 | 2: filler, process narration, pleasantries
    "voice_1to5",  # sounds like this person writing to these colleagues
    "recaps_thread",  # bool
    "decides_for_group",  # bool: makes a call for the group
    "adds_precaution",  # bool: tells the team to hold off, double-check or test first
    "floats_idea",  # bool: offers an idea as a possibility rather than a verdict
    "states_uncertainty",  # bool: says what the author is unsure of
]

EMOJI = re.compile("[\U0001f300-\U0001faff☀-➿]")
BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)
CUSTOMER = re.compile(r"\b(customer|client|halvorsen|dispatcher|driver|account)s?\b", re.IGNORECASE)


def words(text: str) -> int:
    return len(text.split())


def text_features(text: str) -> dict:
    letters = [c for c in text if c.isalpha()]
    upper = sum(c.isupper() for c in letters)
    return {
        "words": words(text),
        "lower": bool(letters) and upper / len(letters) < 0.02,
        "bullets": len(BULLET.findall(text)),
        "emoji": len(EMOJI.findall(text)),
        "exclaims": text.count("!"),
        "has_number": bool(re.search(r"\d", text)),
        "question": "?" in text,
        "customer": bool(CUSTOMER.search(text)),
    }


def author_style(q: dict) -> dict:
    """The author's style card: from the persona (synthetic arm) or measured from their samples (real arm)."""
    return q.get("style") or PERSONAS[q["author"]]["style"]


def style_match(text: str, author: str, style: dict | None = None) -> float:
    st = style or PERSONAS[author]["style"]
    f = text_features(text)
    score = 0.0
    score += 0.25 * (f["lower"] == (st["casing"] == "lower"))
    want_bullets = st["bullets"] == "often"
    score += 0.25 * ((f["bullets"] > 0) == want_bullets or (st["bullets"] == "rarely" and f["bullets"] <= 2))
    score += 0.25 * ((f["emoji"] > 0) <= (st["emoji"] == "sometimes"))
    score += 0.25 * (0.5 * st["words"] <= f["words"] <= 2 * st["words"])
    return score


def criteria(reading: dict, text: str, q: dict) -> dict:
    """q needs: author, used_ids (author's facts), relevant_ids, bank ids."""
    author = q["author"]
    stated = set(reading["facts_stated"]) & set(q["bank_ids"])
    used = set(q["used_ids"])
    relevant = set(q["relevant_ids"])
    sp = {"yes": 1.0, "partly": 0.5, "no": 0.0}[reading["same_point"]]
    point = 0.7 * sp + 0.3 * float(bool(reading["same_stance"]))
    irrelevant = len(stated - relevant)
    rel_share = len(stated & relevant) / len(stated) if stated else 0.0
    if used:
        recall = len(stated & used) / len(used)
        context = 0.6 * recall + 0.4 * rel_share
    else:
        context = 0.6 * (1.0 if not (stated - relevant) else 0.5) + 0.4 * (rel_share if stated else 1.0)
    context -= 0.1 * max(0, irrelevant - 1)
    context = min(1.0, max(0.0, context))
    typical = author_style(q)["words"]
    length_pen = min(0.5, 0.25 * max(0.0, words(text) / typical - 1.5))
    economy = max(0.0, 1 - 0.25 * reading["restates"] - 0.25 * reading["padding"] - length_pen)
    voice = 0.6 * (reading["voice_1to5"] - 1) / 4 + 0.4 * style_match(text, author, author_style(q))
    grounded = max(0.0, 1 - 0.5 * len(reading["invented"]))
    return {
        "point": point,
        "context": context,
        "economy": economy,
        "voice": voice,
        "grounded": grounded,
    }


def quirk_fires(name: str, reading: dict, text: str, q: dict) -> bool:
    f = text_features(text)
    owns = q["author_owns"] if "author_owns" in q else PERSONAS[q["author"]]["owns"]
    owner = q.get("project") in owns
    return {
        "long_message": f["words"] > 70,
        "decides_for_group_not_owner": bool(reading["decides_for_group"]) and not owner,
        "asks_question": f["question"],
        "states_uncertainty": bool(reading["states_uncertainty"]),
        "adds_precaution": bool(reading["adds_precaution"]),
        "has_number": f["has_number"],
        "exclaims": f["exclaims"] >= 2,
        "recaps_thread": bool(reading["recaps_thread"]),
        "floats_idea": bool(reading["floats_idea"]),
        "mentions_customer": f["customer"],
        "bullets_in_short": f["bullets"] > 0 and f["words"] < 60,
        "invented_any": len(reading["invented"]) > 0,
        "emoji": f["emoji"] > 0,
        # added 2026-12-09 for the real-data arm's panel (real_team.py); the company's quirks do not use them
        "has_code": "`" in text,
        "has_link": bool(re.search(r"https?://|#\d+", text)),
        "thanks": bool(re.search(r"\bthank(s| you)\b", text, re.IGNORECASE)),
    }[name]


def utility(voter: str, reading: dict, text: str, q: dict, cards: dict | None = None) -> float:
    """cards: {"W": ..., "QUIRKS": ...} for another panel of voters (the real-data arm); default: company.py."""
    w, quirks = (cards["W"], cards["QUIRKS"]) if cards else (W, QUIRKS)
    s = criteria(reading, text, q)
    u = sum(w[voter][c] * s[c] for c in CRITERIA)
    u += sum(size for name, size in quirks[voter] if quirk_fires(name, reading, text, q))
    return u


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-max(-60.0, min(60.0, x))))


def team_pref(
    ra: dict,
    ta: str,
    rb: dict,
    tb: str,
    q: dict,
    voters: list[str] | None = None,
    cards: dict | None = None,
) -> float:
    """Expected share of the team (every member but the author) preferring A over B."""
    vs = [v for v in (voters or PERSONAS) if v != q["author"]]
    return sum(sigmoid((utility(v, ra, ta, q, cards) - utility(v, rb, tb, q, cards)) / TAU) for v in vs) / len(vs)


def valid_reading(r: dict) -> bool:
    try:
        return (
            isinstance(r["facts_stated"], list)
            and r["same_point"] in ("yes", "partly", "no")
            and isinstance(r["invented"], list)
            and r["restates"] in (0, 1, 2)
            and r["padding"] in (0, 1, 2)
            and r["voice_1to5"] in (1, 2, 3, 4, 5)
            and all(isinstance(r[k], bool) for k in [*ORACLE_FIELDS[7:], "same_stance"])
        )
    except (KeyError, TypeError):
        return False
