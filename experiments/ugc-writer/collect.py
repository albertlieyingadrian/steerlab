"""Collect YouTube Shorts that promote an app or product: captions and metadata only, never video or audio.

Rules (fixed 2026-12-03):
- yt-dlp only, run from the Mac on a normal connection, no cookies, no proxies, no IP rotation, no bot-check evasion;
- slow: yt-dlp's own request/subtitle sleeps plus a 4-9 s pause between videos and between searches;
- if YouTube blocks or rate-limits (bot check, HTTP 429), stop at once and record why in data/collect_status.json;
- selection: English Shorts (<= 180 s) promoting an app or product, English captions (creator or auto, recorded),
  >= 50,000 views; queries = the brand names in the original's arena dataset plus generic queries;
- transcripts stay in data/ (gitignored) and the Drive backup; only video ids and aggregates are ever published.

    python collect.py search                 # flat searches -> data/candidates.jsonl (ids, views, durations)
    python collect.py fetch --target 100     # captions + metadata until `target` usable videos -> data/videos.jsonl
    python collect.py stats                  # caption rate, view/like spread, brands
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.parse import quote_plus

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RAW = DATA / "raw"
YTDLP = str(Path.home() / ".local/bin/yt-dlp")
MIN_VIEWS = 50_000
MAX_SECONDS = 180
PER_BRAND = 10
BRAND_SUFFIXES = ("#shorts", "app review")
SEARCH_N = 20
BLOCK_PATTERNS = (
    "confirm you",
    "not a bot",
    "429",
    "too many requests",
    "rate-limit",
    "rate limit",
    "blocked",
)
GENERIC = [
    "app review #shorts",
    "apps you need #shorts",
    "this app changed my life #shorts",
    "best iphone apps #shorts",
    "tiktok made me buy it #shorts",
    "amazon finds #shorts",
    "product review #shorts",
    "skincare product review #shorts",
    "study app #shorts",
    "ai app you need #shorts",
    "productivity app #shorts",
    "dating app review #shorts",
    "fitness app #shorts",
    "language learning app #shorts",
    "budgeting app #shorts",
    "gadget review #shorts",
]
V2_N = 40
GENERIC_V2 = [
    "app review",
    "best apps 2026",
    "apps you need on your phone",
    "underrated apps",
    "iphone apps you need",
    "android apps you need",
    "ai app review",
    "photo editing app",
    "video editing app",
    "study tips app",
    "language learning app",
    "budget app review",
    "investing app review",
    "dating app",
    "fitness app review",
    "meditation app",
    "habit tracker app",
    "sleep app",
    "skincare product review",
    "makeup product review",
    "hair product review",
    "amazon must haves",
    "amazon gadgets",
    "kitchen gadget review",
    "tech gadget review",
    "phone accessory review",
    "gaming accessory review",
    "supplement review",
    "snack review",
    "drink review",
    "travel app",
    "esim review",
    "password manager",
    "vpn review",
    "note taking app",
    "productivity app",
    "parenting app",
    "pet product review",
    "golf app",
    "running app",
]
# Third batch (2026-12-07): the per-brand cap had used up the arena brands, so only generic phrases add videos.
# Same style and filter as GENERIC_V2, none repeating an earlier query.
GENERIC_V3 = [
    "app that pays you",
    "money saving app",
    "credit score app",
    "side hustle app",
    "calorie counting app",
    "workout app review",
    "yoga app",
    "period tracker app",
    "baby monitor app",
    "kids learning app",
    "reading app",
    "audiobook app",
    "podcast app",
    "music app review",
    "drawing app",
    "photo app hack",
    "ai video app",
    "ai photo app",
    "ai homework app",
    "flashcard app",
    "math app",
    "coding app",
    "chess app",
    "puzzle game app",
    "mobile game ad",
    "shopping app haul",
    "secondhand clothes app",
    "food delivery app review",
    "grocery app",
    "recipe app",
    "meal planning app",
    "plant care app",
    "home workout gadget",
    "massage gun review",
    "electric toothbrush review",
    "wireless earbuds review",
    "phone case review",
    "portable charger review",
    "smart watch review",
    "car gadget review",
]


class SearchFailed(RuntimeError):
    """yt-dlp exited with an error and no results (a network failure, not an answer): the query is not marked done."""


COMMON = ["--no-update", "--ignore-config", "--no-warnings"]


class Blocked(RuntimeError):
    pass


def brands() -> list[str]:
    rows = [json.loads(line) for f in ("test_arena.jsonl", "round2_winners.jsonl") for line in (DATA / f).open()]
    return sorted({r["brand"] for r in rows if r.get("brand")})


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def pause(lo: float = 4.0, hi: float = 9.0) -> None:
    time.sleep(random.uniform(lo, hi))


def run(args: list[str], timeout: int = 180) -> subprocess.CompletedProcess:
    p = subprocess.run(
        [YTDLP, *COMMON, *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    err = (p.stderr or "").lower()
    if p.returncode != 0 and any(k in err for k in BLOCK_PATTERNS):
        raise Blocked(p.stderr.strip()[-500:])
    return p


def status(**kw) -> None:
    path = DATA / "collect_status.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **kw, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()] if path.exists() else []


def append(path: Path, row: dict) -> None:
    with path.open("a") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------------------------------------- search
def cmd_search(limit: int | None, v2: bool = False, only: list | None = None, v3: bool = False) -> None:
    out = DATA / "candidates.jsonl"
    done = {r["query"] for r in read_jsonl(DATA / "searches.jsonl")}
    tag = "v3:" if v3 else ("v2:" if v2 else "")
    if v2:  # YouTube's own "under 4 minutes" results filter: far more Shorts per request than ytsearch
        queries = [(b, b.replace("-", " ")) for b in brands()] + [(None, q) for q in GENERIC + GENERIC_V2]
    else:
        queries = [(b, f"{b.replace('-', ' ')} {suffix}") for b in brands() for suffix in BRAND_SUFFIXES]
        queries += [(None, q) for q in GENERIC]
    random.Random(0).shuffle(queries)
    if limit:
        queries = queries[:limit]
    if only is not None:  # collect_daemon.py: one query at a time, its own pacing
        queries = only
    seen = {r["id"] for r in read_jsonl(out)}
    for i, (brand, q) in enumerate(queries):
        if tag + q in done:
            continue
        try:
            if v2 or v3:
                url = f"https://www.youtube.com/results?search_query={quote_plus(q)}&sp=EgIYAQ%253D%253D"
                p = run(["--flat-playlist", "-j", "--playlist-end", str(V2_N), url])
            else:
                p = run(["--flat-playlist", "-j", f"ytsearch{SEARCH_N}:{q}"])
        except Blocked as e:
            status(state="blocked", stage="search", query=q, error=str(e))
            raise SystemExit(f"BLOCKED during search: {e}") from e
        if p.returncode != 0 and not p.stdout.strip():
            if only is not None:
                raise SearchFailed(f"{q!r}: rc {p.returncode}: {(p.stderr or '').strip()[-160:]}")
            continue
        n_keep = 0
        for line in p.stdout.splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            vid, dur, views = d.get("id"), d.get("duration"), d.get("view_count")
            if not vid or vid in seen or dur is None or views is None:
                continue
            if dur > MAX_SECONDS or views < MIN_VIEWS:
                continue
            if brand and norm(brand) not in norm(d.get("title") or ""):
                continue  # brand queries: the brand must be named in the title (cuts unrelated hits before fetching)
            official = bool(brand) and norm(brand) in norm(d.get("channel") or d.get("uploader") or "")
            row = {
                "id": vid,
                "query": tag + q,
                "query_brand": brand,
                "title": d.get("title"),
                "channel": d.get("channel"),
                "duration": dur,
                "views_search": views,
                "official_channel": official,
            }
            seen.add(vid)
            append(out, row)
            n_keep += 1
        append(
            DATA / "searches.jsonl",
            {"query": tag + q, "brand": brand, "rc": p.returncode, "kept": n_keep},
        )
        print(f"[search {i + 1}/{len(queries)}] {q!r}: kept {n_keep}", flush=True)
        if only is None:
            pause()
    status(state="searched", candidates=len(read_jsonl(out)))


# ----------------------------------------------------------------------------------------------------------- fetch
def clean_json3(path: Path) -> str:
    d = json.loads(path.read_text())
    words = []
    for ev in d.get("events", []):
        for seg in ev.get("segs", []) or []:
            words.append(seg.get("utf8", ""))
    text = "".join(words)
    text = re.sub(r"\[(music|applause|laughter|__)\]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    # auto captions sometimes repeat a rolling line; drop immediate duplicate sentences
    parts, out = re.split(r"(?<=[.!?])\s+", text), []
    for s in parts:
        if not out or s != out[-1]:
            out.append(s)
    return " ".join(out)


def english(info: dict, source: str) -> bool:
    lang = (info.get("language") or "").lower()
    if lang:
        return lang.startswith("en")
    if source == "creator":
        return True
    return any(k.startswith("en-orig") for k in (info.get("automatic_captions") or {}))


def pick_order(cands: list[dict]) -> list[dict]:
    """Round-robin over query brands (highest views first within a brand) so no brand dominates."""
    by: dict[str, list[dict]] = {}
    for c in cands:
        by.setdefault(c["query_brand"] or f"generic:{c['query']}", []).append(c)
    for v in by.values():
        v.sort(key=lambda c: -c["views_search"])
    keys = sorted(by)
    random.Random(1).shuffle(keys)
    order = []
    for _ in range(PER_BRAND):
        for key in keys:
            if by[key]:
                order.append(by[key].pop(0))
    return order


def cmd_fetch(target: int) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    out = DATA / "videos.jsonl"
    attempts = DATA / "attempts.jsonl"
    tried = {r["id"] for r in read_jsonl(attempts)}
    usable = sum(r["usable"] for r in read_jsonl(attempts))
    cands = [c for c in read_jsonl(DATA / "candidates.jsonl") if not c["official_channel"]]
    order = [c for c in pick_order(cands) if c["id"] not in tried]
    print(
        f"{usable} usable so far; {len(order)} candidates left; target {target}",
        flush=True,
    )
    for c in order:
        if usable >= target:
            break
        vid = c["id"]
        args = [
            "--skip-download",
            "--write-info-json",
            "--write-subs",
            "--write-auto-subs",
            "--sub-langs",
            "en",
            "--sub-format",
            "json3",
            "--sleep-requests",
            "2",
            "--sleep-subtitles",
            "3",
            "-o",
            str(RAW / "%(id)s.%(ext)s"),
            f"https://www.youtube.com/shorts/{vid}",
        ]
        try:
            p = run(args)
        except Blocked as e:
            status(state="blocked", stage="fetch", id=vid, error=str(e), usable=usable)
            raise SystemExit(f"BLOCKED during fetch: {e}") from e
        except subprocess.TimeoutExpired:
            append(attempts, {"id": vid, "usable": False, "why": "timeout"})
            continue
        info_p = RAW / f"{vid}.info.json"
        sub_p = RAW / f"{vid}.en.json3"
        row = {"id": vid, "usable": False}
        if not info_p.exists():
            row["why"] = "no_info:" + (p.stderr or "").strip()[-160:]
        else:
            info = json.loads(info_p.read_text())
            subs, autos = (
                info.get("subtitles") or {},
                info.get("automatic_captions") or {},
            )
            source = "creator" if "en" in subs else ("auto" if "en" in autos else None)
            meta = {
                "id": vid,
                "query": c["query"],
                "query_brand": c["query_brand"],
                "title": info.get("title"),
                "description": (info.get("description") or "")[:1500],
                "channel": info.get("channel"),
                "channel_id": info.get("channel_id"),
                "channel_followers": info.get("channel_follower_count"),
                "duration": info.get("duration"),
                "upload_date": info.get("upload_date"),
                "views": info.get("view_count"),
                "likes": info.get("like_count"),
                "comments": info.get("comment_count"),
                "language": info.get("language"),
                "caption_source": source,
                "tags": (info.get("tags") or [])[:20],
            }
            info_p.unlink()  # keep only the slim metadata above
            if source is None or not sub_p.exists():
                row["why"] = "no_en_captions"
            elif not english(info, source):
                row["why"] = f"not_english:{info.get('language')}"
            elif (meta["views"] or 0) < MIN_VIEWS:
                row["why"] = "views"
            else:
                meta["transcript"] = clean_json3(sub_p)
                if len(meta["transcript"].split()) < 15:
                    row["why"] = "too_short"
                else:
                    row["usable"] = True
                    append(out, meta)
                    usable += 1
            row["caption_source"] = source
            row["views"] = meta["views"]
            row["likes"] = meta["likes"]
        if sub_p.exists():
            sub_p.rename(RAW / f"{vid}.captions.json3")  # keep the raw caption file for audit
        append(attempts, row)
        tried.add(vid)
        print(
            f"[fetch] {vid} usable={row['usable']} {row.get('why', '')} total={usable}",
            flush=True,
        )
        status(state="fetching", usable=usable, attempted=len(tried))
        pause()
    status(state="fetched", usable=usable)


# ----------------------------------------------------------------------------------------------------------- stats
def cmd_stats() -> None:
    import numpy as np

    att = read_jsonl(DATA / "attempts.jsonl")
    vids = read_jsonl(DATA / "videos.jsonl")
    why = Counter(str(r.get("why", "usable")).split(":")[0] for r in att)
    have_info = [r for r in att if not str(r.get("why", "")).startswith(("no_info", "timeout"))]
    cap = [r for r in have_info if r.get("caption_source")]
    print(
        f"attempted {len(att)}; with metadata {len(have_info)}; with English captions {len(cap)} "
        f"({len(cap) / max(len(have_info), 1):.0%}); usable {len(vids)}"
    )
    print("outcomes:", dict(why))
    if vids:
        v = np.array([x["views"] for x in vids], float)
        lk = np.array([x["likes"] or 0 for x in vids], float)
        src = Counter(x["caption_source"] for x in vids)

        def q(a):
            return ", ".join(f"p{p}={np.percentile(a, p):,.1f}" for p in (0, 25, 50, 75, 100))

        print("caption source:", dict(src))
        print("views:", q(v))
        print("likes:", q(lk), f"(missing {sum(x['likes'] is None for x in vids)})")
        print("likes per 1000 views:", q(lk / v * 1000))
        print("words:", q(np.array([len(x["transcript"].split()) for x in vids], float)))
        b = Counter(x["query_brand"] or "generic" for x in vids)
        print(
            f"brands {len(b)} (generic videos {b.get('generic', 0)}):",
            b.most_common(15),
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["search", "fetch", "stats"])
    ap.add_argument("--target", type=int, default=100)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--v2", action="store_true")
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    if a.cmd == "search":
        cmd_search(a.limit, a.v2)
    elif a.cmd == "fetch":
        cmd_fetch(a.target)
    else:
        cmd_stats()


if __name__ == "__main__":
    sys.exit(main())
