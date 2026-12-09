"""Multi-day, resumable caption collector (user rules, Dec 3, after YouTube returned HTTP 429 to yt-dlp).

    cd experiments/ugc-writer
    nohup data/venv-tinker/bin/python collect_daemon.py run >> data/daemon.out 2>&1 &   # start or resume
    data/venv-tinker/bin/python collect_daemon.py status                                # progress

Rules:
- Captions with `youtube-transcript-api` (per video: the watch page, the player API, the caption file; no video or
  audio). Views, likes, publish date and description are read from that same watch page: no extra requests. Title,
  duration and channel come from the earlier search step.
- Cool-down: no YouTube request until 3 hours after the last 429 (02:33:12 local, Dec 3).
- One video at a time, a random 30-60 s gap before every YouTube request unit (a video or a search), at most 150
  units a day, from this Mac's normal connection: no proxies, no browser cookies (a fresh session per video), no IP or
  user-agent rotation, no retries on a block.
- On any 429 / RequestBlocked / IpBlocked: stop for the day, log it, resume no sooner than 24 hours later. Blocked on
  two days in a row: stop entirely (state "stopped") and wait for a person.
- Target 500 usable videos: the remaining yt-dlp candidates first, then one slow search (YouTube's "under 4 minutes"
  filter, a remaining arena brand or generic phrase) whenever candidates run out; searches count toward the 150.
- After each day: back up data/ (no venv) to the Drive folder "AI experiment storage". At 300 usable, write
  data/READY_300 (downstream training may start); at 500, state "done".
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import collect as C
import requests
from youtube_transcript_api import (
    IpBlocked,
    NoTranscriptFound,
    RequestBlocked,
    YouTubeRequestFailed,
    YouTubeTranscriptApi,
)

DATA = C.DATA
STATE = DATA / "daemon_state.json"
LOG = DATA / "daemon.log"
DAILY_CAP = 150
GAP = (30, 60)
LANGS = ["en", "en-US", "en-GB"]
SANITY_N = 12  # a session whose first 12 attempts all fail with one unexpected error stops (state "error")
TARGET, READY = 500, 300
COOL_DOWN = timedelta(hours=3, minutes=2)
DRIVE_FOLDER = "1bw-EbXTq3oPlHIADf4Civ4kJgb8q5bOR"
GWS = str(Path.home() / "n/bin/gws")


class Blocked(RuntimeError):
    pass


class NetworkDown(RuntimeError):
    """This Mac's connection failed (DNS, connect): no answer from YouTube, so nothing is marked done."""


NET_WAIT_S, NET_MAX = 600, 6  # wait 10 min after a network failure; end the session after 6 in a row


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with LOG.open("a") as fh:
        fh.write(line + "\n")


def usable_count() -> int:
    return len(C.read_jsonl(DATA / "videos.jsonl"))


def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    last = json.loads((DATA / "collect_status.json").read_text())
    after = datetime.fromisoformat(last["time"]) + COOL_DOWN
    return {
        "state": "waiting",
        "allowed_after": after.isoformat(timespec="seconds"),
        "sessions": [],
    }


def save_state(st: dict) -> None:
    st["usable"] = usable_count()
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1) + "\n")
    tmp.replace(STATE)


# ------------------------------------------------------------------------------------------------ one video
def _json_after(html: str, marker: str) -> dict:
    i = html.find(marker)
    if i < 0:
        return {}
    j = html.find("{", i)
    try:
        return json.JSONDecoder().raw_decode(html[j:])[0]
    except ValueError:
        return {}


def _int(s) -> int | None:
    s = str(s) if s is not None else ""
    return int(re.sub(r"[^\d]", "", s)) if re.search(r"\d", s) else None


def page_meta(html: str) -> dict:
    pr = _json_after(html, "ytInitialPlayerResponse")
    vd, mf = (
        pr.get("videoDetails", {}),
        pr.get("microformat", {}).get("playerMicroformatRenderer", {}),
    )
    like_pats = [
        r"along with ([\d,]+) other people",
        r'"label":"([\d,]+) likes?"',
        r'"likeCount":"?(\d+)',
    ]
    like_cands = sorted({_int(m) for pat in like_pats for m in re.findall(pat, html)} - {None})
    subs = re.search(
        r'"subscriberCountText":\{"accessibility":\{"accessibilityData":\{"label":"([^"]+)"',
        html,
    )
    return {
        "views": _int(vd.get("viewCount")),
        "likes": like_cands[-1] if like_cands else None,  # the video's own count is the largest on the page
        "likes_candidates": like_cands[-5:],
        "description": (vd.get("shortDescription") or "")[:1500],
        "channel_id": vd.get("channelId"),
        "upload_date": (mf.get("publishDate") or "")[:10].replace("-", "") or None,
        "channel_followers_text": subs.group(1) if subs else None,
        "keywords": (vd.get("keywords") or [])[:20],
    }


def fetch_one(c: dict) -> tuple[dict, dict | None]:
    """Returns (attempt row, video row or None). Raises Blocked on any rate limit or block."""
    sess = requests.Session()  # fresh per video: no cookies carried between videos
    pages: list[str] = []

    def keep(resp, *a, **k):
        if resp.status_code == 429:
            raise Blocked(f"HTTP 429 on {resp.url.split('?')[0]}")
        if resp.request.method == "GET" and "/watch?" in resp.url and resp.status_code == 200:
            pages.append(resp.text)

    sess.hooks["response"].append(keep)
    api = YouTubeTranscriptApi(http_client=sess)
    row = {"id": c["id"], "usable": False, "fetcher": "youtube-transcript-api"}
    try:
        tl = api.list(c["id"])
        try:
            tr, source = tl.find_manually_created_transcript(LANGS), "creator"
        except NoTranscriptFound:
            tr, source = tl.find_generated_transcript(LANGS), "auto"
        fetched = tr.fetch()
    except Blocked:
        raise
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
        raise NetworkDown(type(e).__name__) from e
    except (RequestBlocked, IpBlocked) as e:
        raise Blocked(type(e).__name__) from e
    except YouTubeRequestFailed as e:
        if "429" in str(e):
            raise Blocked("HTTP 429 (YouTubeRequestFailed)") from e
        row["why"] = "request_failed"
        return row, None
    except NoTranscriptFound:
        row["why"] = "no_en_captions"
        return row, None
    except Exception as e:
        row["why"] = type(e).__name__
        return row, None
    meta = page_meta(pages[0]) if pages else {}
    text = " ".join(s.text for s in fetched)
    text = re.sub(r"\[(music|applause|laughter|__)\]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    views = meta.get("views") or c["views_search"]
    row.update({"caption_source": source, "views": views, "likes": meta.get("likes")})
    if len(text.split()) < 15:
        row["why"] = "too_short"
        return row, None
    if (views or 0) < C.MIN_VIEWS:
        row["why"] = "views"
        return row, None
    video = {
        "id": c["id"],
        "query": c["query"],
        "query_brand": c["query_brand"],
        "title": c["title"],
        "description": meta.get("description", ""),
        "channel": c["channel"],
        "channel_id": meta.get("channel_id"),
        "channel_followers": None,
        "channel_followers_text": meta.get("channel_followers_text"),
        "duration": c["duration"],
        "upload_date": meta.get("upload_date"),
        "views": views,
        "views_search": c["views_search"],
        "likes": meta.get("likes"),
        "likes_candidates": meta.get("likes_candidates"),
        "comments": None,
        "language": "en",
        "caption_source": source,
        "caption_language": tr.language_code,
        "tags": meta.get("keywords", []),
        "transcript": text,
        "fetcher": "youtube-transcript-api",
    }
    row["usable"] = True
    return row, video


# ------------------------------------------------------------------------------------------------ one day
def candidates_left() -> list[dict]:
    tried = {r["id"] for r in C.read_jsonl(DATA / "attempts.jsonl")}
    cands = [c for c in C.read_jsonl(DATA / "candidates.jsonl") if not c["official_channel"]]
    return [c for c in C.pick_order(cands) if c["id"] not in tried]


def one_search() -> int:
    """The next not-yet-run filtered search (collect.py --v2 order). Returns candidates added, -1 if none left."""
    done = {r["query"] for r in C.read_jsonl(DATA / "searches.jsonl")}
    queries = [(b, b.replace("-", " ")) for b in C.brands()] + [(None, q) for q in C.GENERIC + C.GENERIC_V2]
    random.Random(0).shuffle(queries)
    todo = [("v2", b, q) for b, q in queries if "v2:" + q not in done]
    todo += [("v3", None, q) for q in C.GENERIC_V3 if "v3:" + q not in done]  # 2026-12-07 batch, in list order
    if not todo:
        return -1
    batch, b, q = todo[0]
    before = len(C.read_jsonl(DATA / "candidates.jsonl"))
    try:
        C.cmd_search(limit=None, v2=batch == "v2", v3=batch == "v3", only=[(b, q)])
    except SystemExit as e:  # collect.py exits with "BLOCKED during search"
        raise Blocked(str(e)) from e
    except C.SearchFailed as e:
        raise NetworkDown(str(e)) from e
    return len(C.read_jsonl(DATA / "candidates.jsonl")) - before


def backup() -> None:
    bdir = DATA / "backups"
    bdir.mkdir(exist_ok=True)
    name = f"ugc-writer-data-{datetime.now():%Y-%m-%d-%H%M}.tar.gz"
    with tarfile.open(bdir / name, "w:gz") as tar:
        for p in DATA.iterdir():
            if p.name in ("venv-tinker", "backups"):
                continue
            tar.add(p, arcname=f"data/{p.name}")
    body = json.dumps({"name": name, "parents": [DRIVE_FOLDER]})
    cmd = [
        GWS,
        "drive",
        "files",
        "create",
        "--json",
        body,
        "--upload",
        name,
        "--upload-content-type",
        "application/gzip",
    ]
    r = subprocess.run(cmd, check=False, cwd=bdir, capture_output=True, text=True)
    ok = '"id"' in r.stdout
    log(f"backup {name}: {'uploaded to Drive' if ok else 'UPLOAD FAILED ' + (r.stdout + r.stderr)[-200:]}")
    for old in sorted(bdir.glob("*.tar.gz"))[:-2]:  # keep the last two locally
        old.unlink()


def run_day(st: dict) -> None:
    sess = {"date": f"{datetime.now():%Y-%m-%d}", "start": datetime.now().isoformat(timespec="seconds"),
            "units": 0, "usable_added": 0, "blocked": False}  # fmt: skip
    st["sessions"].append(sess)
    st["state"] = "collecting"
    save_state(st)
    log(f"session start; usable so far {usable_count()}")
    try:

        def today_units() -> int:
            return sum(x["units"] for x in st["sessions"] if x["date"] == sess["date"])

        while today_units() < DAILY_CAP and usable_count() < TARGET:
            cands = candidates_left()
            time.sleep(random.uniform(*GAP))
            sess["units"] += 1
            try:
                if not cands:
                    added = one_search()
                else:
                    added = None
                    row, video = fetch_one(cands[0])
            except NetworkDown as e:
                sess["net_fail"] = sess.get("net_fail", 0) + 1
                log(f"network down ({e}); nothing recorded; wait {NET_WAIT_S // 60} min ({sess['net_fail']} in a row)")
                if sess["net_fail"] >= NET_MAX:
                    sess["network"] = True
                    log("network down too long: ending the session")
                    break
                save_state(st)
                time.sleep(NET_WAIT_S)
                continue
            sess["net_fail"] = 0
            if not cands:
                if added < 0:
                    log("no candidates and no searches left")
                    st["state"] = "exhausted"
                    break
                log(f"search: +{added} candidates")
                save_state(st)
                continue
            C.append(DATA / "attempts.jsonl", row)
            if video:
                C.append(DATA / "videos.jsonl", video)
                sess["usable_added"] += 1
            n = usable_count()
            sess.setdefault("why", []).append(row.get("why", "ok"))
            first = sess["why"][:SANITY_N]
            odd = {"no_en_captions", "too_short", "views", "ok"}
            if (
                len(first) == SANITY_N
                and len(sess["why"]) == SANITY_N
                and not sess["usable_added"]
                and len(set(first)) == 1
                and first[0] not in odd
            ):
                st["state"] = "error"
                log(f"SANITY STOP: first {SANITY_N} attempts all failed with {first[0]}; a person must look")
                break
            log(f"{row['id']} usable={row['usable']} {row.get('why', '')} {row.get('caption_source') or ''} total={n}")
            if n >= READY and not (DATA / "READY_300").exists():
                (DATA / "READY_300").write_text(f"{datetime.now().isoformat()} usable={n}\n")
                log(f"READY: {n} usable videos; downstream training may start")
            save_state(st)
    except Blocked as e:
        sess["blocked"], sess["error"] = True, str(e)
        log(f"BLOCKED: {e}; stopping for the day")
    sess["end"] = datetime.now().isoformat(timespec="seconds")
    now = datetime.now()
    if usable_count() >= TARGET:
        st["state"] = "done"
    elif st["state"] in ("exhausted", "error"):
        pass
    elif sess.get("network"):
        st["state"] = "waiting"
        st["allowed_after"] = (now + timedelta(hours=1)).isoformat(timespec="seconds")
    elif sess["blocked"]:
        prev = st["sessions"][:-1]
        yesterday = (now - timedelta(days=1)).strftime("%Y-%m-%d")
        if prev and prev[-1].get("blocked") and prev[-1]["date"] in (yesterday, sess["date"]):
            st["state"] = "stopped"
            log("blocked two days in a row: stopping entirely; a person must decide")
        else:
            st["state"] = "waiting"
            st["allowed_after"] = (now + timedelta(hours=24)).isoformat(timespec="seconds")
    else:
        st["state"] = "waiting"
        start = datetime.fromisoformat(sess["start"])
        st["allowed_after"] = max(start + timedelta(hours=24), now + timedelta(hours=12)).isoformat(timespec="seconds")
    save_state(st)
    backup()


def cmd_run() -> None:
    st = load_state()
    save_state(st)
    log(f"daemon up; state {st['state']}, allowed after {st['allowed_after']}, usable {usable_count()}")
    while st["state"] in ("waiting", "collecting"):
        wait = (datetime.fromisoformat(st["allowed_after"]) - datetime.now()).total_seconds()
        if wait > 0:
            time.sleep(min(wait, 600))
            st = load_state()
            continue
        run_day(st)
        st = load_state()
    log(f"daemon exits; state {st['state']}, usable {usable_count()}")


def cmd_status() -> None:
    st = load_state()
    vids = C.read_jsonl(DATA / "videos.jsonl")
    att = C.read_jsonl(DATA / "attempts.jsonl")
    src: dict = {}
    for v in vids:
        src[v["caption_source"]] = src.get(v["caption_source"], 0) + 1
    alive = subprocess.run(
        ["pgrep", "-f", "collect_daemon.py run"],
        check=False,
        capture_output=True,
        text=True,
    ).stdout.split()
    print(f"state {st['state']} (process {'running ' + ','.join(alive) if alive else 'NOT running'}); "
          f"allowed after {st.get('allowed_after')}")  # fmt: skip
    print(f"usable {len(vids)} / {TARGET} (ready at {READY}); attempts {len(att)}; caption source {src}; "
          f"candidates left {len(candidates_left())}")  # fmt: skip
    for s in st["sessions"][-5:]:
        print(f"  {s['date']} {s['start'][11:16]}-{(s.get('end') or '')[11:16]} units {s['units']} "
              f"+{s['usable_added']} usable{' BLOCKED: ' + s.get('error', '') if s['blocked'] else ''}")  # fmt: skip
    if LOG.exists():
        print("last log lines:")
        print("".join(LOG.read_text().splitlines(keepends=True)[-5:]), end="")


if __name__ == "__main__":
    {"run": cmd_run, "status": cmd_status}[sys.argv[1] if len(sys.argv) > 1 else "status"]()
