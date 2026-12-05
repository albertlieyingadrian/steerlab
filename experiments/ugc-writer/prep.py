"""Videos -> scripts, brand-level splits and judge pairs (no network; run after `tinker_runs.py classify`).

    ../../.venv/bin/python prep.py

- Keep: the base Inkling calls it a promotion (p >= 0.5); a brand is known (the query brand, or the product it named
  for generic-query videos); not the brand's own channel; transcript not a duplicate of another kept video.
- Splits by brand (brands ordered by sha256 of the name): test brands until >= 15% of videos, then validation brands
  until >= 10% of the rest; every other brand trains. No brand is in two splits.
- strong = views at or above the median of the training videos (theirs: "top half by views").
- Pairs (theirs: one video >= 3x the other's views, each script in <= 12 pairs, A/B order random):
  views       same-brand and cross-brand pairs (theirs: 1,007 of 4,000 same-brand), views ratio >= 3;
  views_norm  any two videos from brands with >= 3 videos in the split, ratio >= 3 on views / brand median views;
  likes       same-brand and cross-brand pairs, like rate (likes per view) ratio >= 1.5.
Writes data/scripts.jsonl, data/pairs/<name>_<split>.jsonl (private) and results/videos.csv,
results/data_stats.json (public: ids and aggregates only).
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import random
import re
from collections import Counter, defaultdict

import numpy as np
from common import DATA, RESULTS, VIDEOS, read_jsonl, save_json, write_jsonl

TEST_SHARE, VAL_SHARE = 0.15, 0.10
MAX_PER_SCRIPT = 12
RULES = {"views": 3.0, "views_norm": 3.0, "likes": 1.5}
NORM_MIN_BRAND = 3
NORM_MAX_PAIRS = 3000


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (s or "").lower()).strip("-")


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def keep_rows() -> tuple[list[dict], Counter]:
    vids = read_jsonl(VIDEOS)
    cls = {r["id"]: r for r in read_jsonl(DATA / "classified.jsonl")}
    why, rows, seen = Counter(), [], set()
    for v in vids:
        c = cls.get(v["id"])
        if c is None:
            why["unclassified"] += 1
            continue
        if c["p_promo"] < 0.5:
            why["not_promo"] += 1
            continue
        brand = v["query_brand"]
        if not brand:
            named = (c.get("brand_named") or "").strip()
            if not named or "none" in named.lower() or len(named) > 40:
                why["no_brand"] += 1
                continue
            brand = slug(named)
        if len(norm(brand)) >= 4 and norm(brand) in norm(v["channel"]):
            why["official_channel"] += 1
            continue
        key = " ".join(v["transcript"].lower().split())[:300]
        if key in seen:
            why["duplicate"] += 1
            continue
        seen.add(key)
        if not v.get("likes"):
            why["likes_hidden(kept)"] += 1
        rows.append(
            {
                "id": v["id"],
                "brand": brand,
                "title": v["title"],
                "channel": v["channel"],
                "channel_followers": v.get("channel_followers"),
                "channel_followers_text": v.get("channel_followers_text"),
                "script": v["transcript"],
                "views": v["views"],
                "likes": v.get("likes"),
                "like_rate": (v["likes"] / v["views"]) if v.get("likes") else None,
                "caption_source": v["caption_source"],
                "duration": v["duration"],
                "upload_date": v["upload_date"],
                "generic_query": v["query_brand"] is None,
            }
        )
    return rows, why


def split(rows: list[dict]) -> None:
    by = defaultdict(list)
    for r in rows:
        by[r["brand"]].append(r)
    # Order brands by a hash of the name, not a seeded shuffle, so a rerun on more videos keeps the same test
    # brands as far as the 15% / 10% shares allow.
    brands = sorted(by, key=lambda b: hashlib.sha256(b.encode()).hexdigest())
    n = len(rows)
    test, val, n_test, n_val = set(), set(), 0, 0
    for b in brands:
        if n_test < TEST_SHARE * n:
            test.add(b)
            n_test += len(by[b])
        elif n_val < VAL_SHARE * (n - n_test):
            val.add(b)
            n_val += len(by[b])
    for r in rows:
        r["split"] = "test" if r["brand"] in test else ("val" if r["brand"] in val else "train")
    med = float(np.median([r["views"] for r in rows if r["split"] == "train"]))
    for r in rows:
        r["strong"] = r["views"] >= med


def as_pair(a: dict, b: dict, winner_is_a: bool, ratio: float, rng: random.Random) -> dict:
    if rng.random() < 0.5:
        a, b, winner_is_a = b, a, not winner_is_a
    return {
        "id_a": a["id"], "brand_a": a["brand"], "title_a": a["title"], "script_a": a["script"],
        "id_b": b["id"], "brand_b": b["brand"], "title_b": b["title"], "script_b": b["script"],
        "winner": "A" if winner_is_a else "B", "ratio": round(ratio, 3), "same_brand": a["brand"] == b["brand"],
    }  # fmt: skip


def make_pairs(rows: list[dict], name: str, rng: random.Random) -> list[dict]:
    if name == "likes":
        rows = [r for r in rows if r["like_rate"]]
        val = {r["id"]: r["like_rate"] for r in rows}
    elif name == "views_norm":
        counts = Counter(r["brand"] for r in rows)
        rows = [r for r in rows if counts[r["brand"]] >= NORM_MIN_BRAND]
        meds = {b: float(np.median([r["views"] for r in rows if r["brand"] == b])) for b in counts}
        val = {r["id"]: r["views"] / meds[r["brand"]] for r in rows}
    else:
        val = {r["id"]: r["views"] for r in rows}
    if name == "views_norm":
        cands = list(itertools.combinations(rows, 2))
        rng.shuffle(cands)
    else:
        # Theirs (METHODOLOGY.md): same-brand and cross-brand pairs (1,007 of 4,000 same-brand). Same-brand pairs
        # are offered first so they are never crowded out by the 12-uses cap; cross-brand pairs fill the rest.
        same = [(a, b) for a, b in itertools.combinations(rows, 2) if a["brand"] == b["brand"]]
        cross = [(a, b) for a, b in itertools.combinations(rows, 2) if a["brand"] != b["brand"]]
        rng.shuffle(same)
        rng.shuffle(cross)
        cands = same + cross
    used, out = Counter(), []
    for a, b in cands:
        hi, lo = max(val[a["id"]], val[b["id"]]), min(val[a["id"]], val[b["id"]])
        if lo <= 0 or hi / lo < RULES[name]:
            continue
        if used[a["id"]] >= MAX_PER_SCRIPT or used[b["id"]] >= MAX_PER_SCRIPT:
            continue
        used[a["id"]] += 1
        used[b["id"]] += 1
        out.append(as_pair(a, b, val[a["id"]] > val[b["id"]], hi / lo, rng))
        if name == "views_norm" and len(out) >= NORM_MAX_PAIRS:
            break
    return out


def q(a) -> dict:
    a = np.asarray(a, float)
    return {f"p{p}": round(float(np.percentile(a, p)), 4) for p in (0, 10, 25, 50, 75, 90, 100)} if len(a) else {}


def main() -> None:
    rows, why = keep_rows()
    split(rows)
    write_jsonl(DATA / "scripts.jsonl", rows)
    rng = random.Random(0)
    pair_counts = {}
    for name in RULES:
        for sp in ("train", "val", "test"):
            ps = make_pairs([r for r in rows if r["split"] == sp], name, rng)
            write_jsonl(DATA / "pairs" / f"{name}_{sp}.jsonl", ps)
            pair_counts[f"{name}_{sp}"] = {
                "pairs": len(ps),
                "brands": len({p["brand_a"] for p in ps}),
                "a_wins": sum(p["winner"] == "A" for p in ps),
                "same_brand": sum(p["same_brand"] for p in ps),
            }
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "videos.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "video_id",
                "url",
                "brand",
                "split",
                "views",
                "likes",
                "caption_source",
                "duration",
                "upload_date",
            ]
        )
        for r in sorted(rows, key=lambda r: (r["split"], r["brand"], r["id"])):
            w.writerow([r["id"], f"https://www.youtube.com/shorts/{r['id']}", r["brand"], r["split"], r["views"],
                        r["likes"], r["caption_source"], r["duration"], r["upload_date"]])  # fmt: skip
    splits = {
        sp: {
            "videos": sum(r["split"] == sp for r in rows),
            "brands": len({r["brand"] for r in rows if r["split"] == sp}),
        }
        for sp in ("train", "val", "test")
    }
    stats = {
        "kept": len(rows),
        "dropped": dict(why),
        "brands": len({r["brand"] for r in rows}),
        "splits": splits,
        "strong_train": sum(r["strong"] and r["split"] == "train" for r in rows),
        "caption_source": dict(Counter(r["caption_source"] for r in rows)),
        "generic_query_videos": sum(r["generic_query"] for r in rows),
        "views": q([r["views"] for r in rows]),
        "likes": q([r["likes"] for r in rows if r["likes"]]),
        "likes_per_1000_views": q([1000 * r["like_rate"] for r in rows if r["like_rate"]]),
        "words": q([len(r["script"].split()) for r in rows]),
        "videos_per_brand": q(list(Counter(r["brand"] for r in rows).values())),
        "pairs": pair_counts,
    }
    save_json("data_stats.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
