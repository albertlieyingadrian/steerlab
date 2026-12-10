"""The synthetic company: personas, projects, and each member's hidden voting preference.

Everything here is fictional and was written before any data was generated (pre-registered in
PREREGISTRATION.md). An open model (the data family, see common.py) writes the fact
store, the threads and every "real" message from these cards; nothing here is a real person or company.

The voter preference is the study's ground truth. A member's utility for a message is

    u_v(m) = sum_c W[v][c] * s_c(m) + sum_q quirk_q(m)

where s_c in [0, 1] are the five criterion scores of the paper's rubric (point and stance, context, economy, voice and
fit, groundedness), computed by `truth.py` from the oracle's reading of the message (which knows the author's hidden
intent and which facts are relevant) plus plain text features, and quirks are small fixed bonuses or penalties.
A vote between messages A and B is a draw with P(A) = sigmoid((u_v(A) - u_v(B)) / TAU).
"""

from __future__ import annotations

COMPANY = "Larkspur"
PRODUCT = "Larkspur Routes"
COMPANY_BLURB = (
    "Larkspur is a 10-person startup selling Larkspur Routes, route-planning and delivery-tracking software for small "
    "regional freight and courier companies. It has about 40 paying customers, 14 months of runway, and is trying to "
    "close its first enterprise contract."
)

PROJECTS = {
    "routes-v2": "Routes v2: a rewrite of the route optimiser (multi-stop, time windows), due to launch this quarter",
    "halvorsen-pilot": "Halvorsen pilot: a paid 8-week pilot with Halvorsen Freight (220 trucks), "
    "the first enterprise deal",
    "warehouse-migration": "Warehouse migration: moving analytics from a nightly Postgres dump to a "
    "column-store warehouse",
    "pricing": "Pricing change: moving from per-seat to per-vehicle pricing for new and existing customers",
    "mobile-crashes": "Driver app stability: a crash spike in the Android driver app after the last release",
    "hiring": "Hiring: two open roles (senior backend engineer, customer success manager) and onboarding",
}

# style: casing ("lower" = mostly lowercase, "sentence" = normal), words (typical length), bullets (never, rarely,
# often), emoji (none, sometimes), marks (free-text habits the writer follows).
PERSONAS = {
    "dana": {
        "name": "Dana Okafor",
        "role": "CEO and cofounder",
        "owns": ["pricing", "halvorsen-pilot", "hiring"],
        "priorities": "runway, closing Halvorsen, not over-promising to customers",
        "relationships": "works closely with Tom on sales and with Felix on the roadmap; trusts Mei's estimates",
        "style": {
            "casing": "lower",
            "words": 25,
            "bullets": "never",
            "emoji": "none",
            "marks": "short, direct, no greetings, often a question back; rarely uses full stops",
        },
    },
    "felix": {
        "name": "Felix Brandt",
        "role": "CTO and cofounder",
        "owns": ["routes-v2", "warehouse-migration"],
        "priorities": "a clean Routes v2 launch, technical debt, not burning out the team",
        "relationships": "manages Mei, Rafael and Sam; argues productively with Aisha about scope",
        "style": {
            "casing": "sentence",
            "words": 60,
            "bullets": "often",
            "emoji": "none",
            "marks": "thinks out loud, gives rough probabilities ('70% sure'), numbered or dashed lists",
        },
    },
    "mei": {
        "name": "Mei Tanaka",
        "role": "backend engineering lead",
        "owns": [],
        "priorities": "realistic estimates, on-call load, Routes v2 correctness",
        "relationships": "reports to Felix; pairs with Sam on data work; pushes back on Tom's timelines",
        "style": {
            "casing": "lower",
            "words": 20,
            "bullets": "rarely",
            "emoji": "none",
            "marks": "terse, numbers first, says 'fwiw' and 'tbh', no sign-off",
        },
    },
    "rafael": {
        "name": "Rafael Costa",
        "role": "mobile and frontend engineer",
        "owns": ["mobile-crashes"],
        "priorities": "driver app stability, shipping small fixes fast",
        "relationships": "reports to Felix; friendly with Grace, who relays driver complaints",
        "style": {
            "casing": "sentence",
            "words": 30,
            "bullets": "never",
            "emoji": "sometimes",
            "marks": "casual and upbeat, an occasional exclamation mark or emoji, short sentences",
        },
    },
    "aisha": {
        "name": "Aisha Rahman",
        "role": "product manager",
        "owns": [],
        "priorities": "scope discipline, customer evidence behind roadmap calls",
        "relationships": "works with everyone; reports to Dana; spars with Felix on scope",
        "style": {
            "casing": "sentence",
            "words": 50,
            "bullets": "rarely",
            "emoji": "none",
            "marks": "full punctuation, asks clarifying questions, frames trade-offs as options",
        },
    },
    "tom": {
        "name": "Tom Whitaker",
        "role": "head of sales",
        "owns": [],
        "priorities": "the Halvorsen deal, pipeline, keeping customers happy about pricing",
        "relationships": "reports to Dana; leans on Grace for customer context; often pushes engineering for dates",
        "style": {
            "casing": "sentence",
            "words": 35,
            "bullets": "never",
            "emoji": "none",
            "marks": "upbeat, customer names up front, exclamation marks, 'quick one:' openers",
        },
    },
    "lena": {
        "name": "Lena Fischer",
        "role": "product designer",
        "owns": [],
        "priorities": "driver and dispatcher usability, not shipping confusing UI",
        "relationships": "works with Rafael on the app and Aisha on specs",
        "style": {
            "casing": "lower",
            "words": 35,
            "bullets": "never",
            "emoji": "none",
            "marks": "soft and tentative, ellipses, 'maybe', defers to owners",
        },
    },
    "sam": {
        "name": "Sam Oyelaran",
        "role": "data engineer",
        "owns": [],
        "priorities": "the warehouse migration, data correctness, cost of queries",
        "relationships": "pairs with Mei; supports Noah's finance reports",
        "style": {
            "casing": "sentence",
            "words": 40,
            "bullets": "rarely",
            "emoji": "none",
            "marks": "precise, puts table and job names in backticks, states caveats",
        },
    },
    "grace": {
        "name": "Grace Liu",
        "role": "customer success lead",
        "owns": [],
        "priorities": "customer trust, churn risk, relaying driver and dispatcher feedback",
        "relationships": "relays customer issues to Rafael and Aisha; supports Tom on Halvorsen",
        "style": {
            "casing": "sentence",
            "words": 45,
            "bullets": "never",
            "emoji": "sometimes",
            "marks": "warm, quotes customers directly, names the customer",
        },
    },
    "noah": {
        "name": "Noah Berg",
        "role": "operations and finance",
        "owns": [],
        "priorities": "cash, invoices, vendor costs, accurate numbers",
        "relationships": "reports to Dana; needs Sam's data for finance reports",
        "style": {
            "casing": "sentence",
            "words": 25,
            "bullets": "rarely",
            "emoji": "none",
            "marks": "brief and formal, exact figures with units, 'Thanks' at the end",
        },
    },
}

CRITERIA = ["point", "context", "economy", "voice", "grounded"]

# Hidden criterion weights per voter (sum to 1). Roughly the paper's order, with each member's own tilt.
W = {
    "dana": {
        "point": 0.35,
        "context": 0.25,
        "economy": 0.25,
        "voice": 0.05,
        "grounded": 0.10,
    },
    "felix": {
        "point": 0.30,
        "context": 0.30,
        "economy": 0.10,
        "voice": 0.10,
        "grounded": 0.20,
    },
    "mei": {
        "point": 0.25,
        "context": 0.25,
        "economy": 0.25,
        "voice": 0.05,
        "grounded": 0.20,
    },
    "rafael": {
        "point": 0.30,
        "context": 0.20,
        "economy": 0.15,
        "voice": 0.25,
        "grounded": 0.10,
    },
    "aisha": {
        "point": 0.35,
        "context": 0.30,
        "economy": 0.10,
        "voice": 0.05,
        "grounded": 0.20,
    },
    "tom": {
        "point": 0.40,
        "context": 0.20,
        "economy": 0.15,
        "voice": 0.20,
        "grounded": 0.05,
    },
    "lena": {
        "point": 0.30,
        "context": 0.20,
        "economy": 0.15,
        "voice": 0.25,
        "grounded": 0.10,
    },
    "sam": {
        "point": 0.25,
        "context": 0.30,
        "economy": 0.10,
        "voice": 0.05,
        "grounded": 0.30,
    },
    "grace": {
        "point": 0.30,
        "context": 0.30,
        "economy": 0.10,
        "voice": 0.20,
        "grounded": 0.10,
    },
    "noah": {
        "point": 0.30,
        "context": 0.20,
        "economy": 0.25,
        "voice": 0.05,
        "grounded": 0.20,
    },
}

# Hidden quirks per voter: (quirk name, size). Definitions are in truth.QUIRKS; each fires on a plain text feature or
# one of the oracle's behaviour flags.
QUIRKS = {
    "dana": [
        ("long_message", -0.06),
        ("decides_for_group_not_owner", -0.05),
        ("asks_question", +0.03),
    ],
    "felix": [("states_uncertainty", +0.04), ("adds_precaution", -0.03)],
    "mei": [("long_message", -0.08), ("has_number", +0.04), ("exclaims", -0.03)],
    "rafael": [("recaps_thread", -0.05), ("floats_idea", +0.03)],
    "aisha": [
        ("decides_for_group_not_owner", -0.06),
        ("asks_question", +0.03),
        ("floats_idea", +0.03),
    ],
    "tom": [("mentions_customer", +0.05), ("adds_precaution", -0.04)],
    "lena": [("bullets_in_short", -0.06), ("exclaims", -0.03), ("floats_idea", +0.04)],
    "sam": [("has_number", +0.03), ("invented_any", -0.05)],
    "grace": [("mentions_customer", +0.04), ("recaps_thread", -0.04)],
    "noah": [("has_number", +0.04), ("long_message", -0.05), ("emoji", -0.03)],
}

TAU = 0.10  # vote noise: P(A) = sigmoid((u_A - u_B) / TAU)


def check() -> None:
    assert set(PERSONAS) == set(W) == set(QUIRKS)
    for v, w in W.items():
        assert set(w) == set(CRITERIA), v
        assert abs(sum(w.values()) - 1) < 1e-9, v


check()
