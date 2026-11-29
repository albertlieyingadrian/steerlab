"""Build the video items, the channel split, the frozen held-out suite and the labelling and teacher jobs.

    .venv/bin/python experiments/sota-video-notes/build_data.py items      # YTSeg + Ep 1 meetings -> data/work/*.jsonl
    .venv/bin/python experiments/sota-video-notes/build_data.py labels     # label jobs for the two open labellers
    .venv/bin/python experiments/sota-video-notes/build_data.py gold       # labeller replies -> gold type and mode
    .venv/bin/python experiments/sota-video-notes/build_data.py teacher    # teacher jobs for train items with gold labels

Sources
- YTSeg (retkowski/ytseg, CC BY-NC-SA 4.0), text config: reference transcripts as sentence lists, creator chapters.
  Sentences carry no times; a line's time is interpolated by word position between its chapter's start and end
  (chapters come from `target_binary_ref`, one flag per sentence, and `raw_chapters`).
- Ep 1's meetings (QMSum: AMI, ICSI, committee; MeetingBank), with real turn times, rebased to the window start.

Split: by channel. Held-out channels are drawn first (seeded) until they hold enough eligible videos; the held-out
suite takes at most 3 videos per channel. A dev set of 30 train-channel videos is used for prompt checks only.
"""

from __future__ import annotations

import ast
import json
import random
import sys
from pathlib import Path

import common as C

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "raw"
WORK = HERE / "data" / "work"
HELD = HERE / "data" / "heldout"
EP1_MEETINGS = (HERE.parents[2] / "sota-meeting-notes" / "experiments" / "sota-meeting-notes" / "data" / "work"
                / "meetings.jsonl")  # fmt: skip
MIN_W, MAX_W = 400, 5000
N_HELD_YT, N_HELD_MEET, PER_CHANNEL_HELD = 100, 20, 3
N_TRAIN_YT, PER_CHANNEL_TRAIN, N_TRAIN_MEET, N_DEV = 3200, 30, 320, 30


def _lst(x):
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except (ValueError, SyntaxError):
            return json.loads(x)
    return list(x)


def ytseg_item(row: dict) -> dict | None:
    sents = [str(s).strip() for s in _lst(row["text_ref"]) if str(s).strip()]
    flags = str(row["target_binary_ref"]).lstrip("|=")
    if len(flags) != len(sents):
        return None
    chapters = _lst(row["raw_chapters"])
    starts = [0.0] + [float(x) for x in _lst(row["chapter_timestamps"])]
    dur = float(row["duration"])
    groups, cur = [], []  # a 1 marks the first sentence of a new chapter
    for s, f in zip(sents, flags):
        if f == "1" and cur:
            groups.append(cur)
            cur = []
        cur.append(s)
    groups.append(cur)
    if len(groups) != len(starts):
        if len(chapters) != len(groups):
            return None
        starts = [float(c["start_time"]) for c in chapters]
    ends = starts[1:] + [dur]
    lines = []  # merge very short sentences into the next, then interpolate by word position inside each chapter
    for g, a, b in zip(groups, starts, ends):
        merged, buf = [], ""
        for s in g:
            buf = f"{buf} {s}".strip()
            if len(buf.split()) >= 6:
                merged.append(buf)
                buf = ""
        if buf:
            if merged:
                merged[-1] += " " + buf
            else:
                merged.append(buf)
        pieces = []  # unpunctuated transcripts hold "sentences" of hundreds of words: cut them into ~30-word lines
        for m in merged:
            w = m.split()
            k = max(1, round(len(w) / 30)) if len(w) > 45 else 1
            step = -(-len(w) // k)
            pieces += [" ".join(w[i : i + step]) for i in range(0, len(w), step)]
        merged = pieces
        tot = sum(len(m.split()) for m in merged) or 1
        acc = 0
        for m in merged:
            lines.append({"t": round(a + (b - a) * acc / tot, 1), "text": m})
            acc += len(m.split())
    return {"id": f"yt-{row['video_id']}", "src": "ytseg", "channel": row["channel_id"], "lines": lines,
            "n_speakers": int(row["num_speakers"]), "duration": dur, "n_chapters": len(groups)}  # fmt: skip


def load_ytseg() -> list[dict]:
    import pandas as pd

    cols = ["text_ref", "target_binary_ref", "raw_chapters", "chapter_timestamps", "channel_id", "video_id",
            "num_speakers", "duration"]  # fmt: skip
    out, bad = [], 0
    for f in sorted((RAW / "ytseg" / "text").glob("*.parquet")):
        for row in pd.read_parquet(f, columns=cols).to_dict("records"):
            it = ytseg_item(row)
            if it is None:
                bad += 1
            else:
                out.append(it)
    print(f"YTSeg: {len(out)} videos built, {bad} skipped (chapter flags did not match)")
    return out


def _abs(ts: str) -> int:
    h, m, s = ts.split(":")
    return 3600 * int(h) + 60 * int(m) + int(s)


def meeting_windows(m: dict, r: random.Random, n: int) -> list[dict]:
    turns = [t for t in m["turns"] if t["text"].strip()]
    w = [len(t["text"].split()) for t in turns]
    total = sum(w)
    if MIN_W <= total <= MAX_W:
        spans = [(0, len(turns))]
    elif total > MAX_W:
        spans = []
        for _ in range(n):
            target = r.randint(1500, 4500)
            start = r.randrange(0, max(1, len(turns) - 20))
            acc, end = 0, start
            while end < len(turns) and acc < target:
                acc += w[end]
                end += 1
            if acc >= MIN_W:
                spans.append((start, end))
    else:
        spans = []
    out = []
    for k, (a, b) in enumerate(spans):
        t0 = _abs(turns[a]["ts"])
        lines = []
        for j in range(a, b):  # long turns are cut into ~30-word lines, timed between this turn and the next
            s0 = float(max(0, _abs(turns[j]["ts"]) - t0))
            s1 = (
                float(max(s0, _abs(turns[j + 1]["ts"]) - t0))
                if j + 1 < len(turns)
                else s0 + len(turns[j]["text"].split()) / 2.5
            )
            w = turns[j]["text"].split()
            parts = max(1, round(len(w) / 30)) if len(w) > 45 else 1
            step = -(-len(w) // parts)
            for i in range(0, len(w), step):
                lines.append(
                    {
                        "t": round(s0 + (s1 - s0) * i / len(w), 1),
                        "spk": turns[j]["spk"],
                        "text": " ".join(w[i : i + step]),
                    }
                )
        out.append({"id": f"mt-{m['mid']}-{k}", "src": f"meeting-{m['source']}", "channel": f"meeting-{m['source']}",
                    "lines": lines, "n_speakers": len({ln['spk'] for ln in lines}), "type_known": "meeting"})  # fmt: skip
    return out


def items() -> None:
    r = random.Random(20261128)
    yt = [it for it in load_ytseg() if MIN_W <= C.n_words(it) <= MAX_W]
    by_ch: dict[str, list[dict]] = {}
    for it in yt:
        by_ch.setdefault(it["channel"], []).append(it)
    chans = sorted(by_ch)
    r.shuffle(chans)
    held_ch, n_held = [], 0
    for c in chans:
        if n_held >= 2 * N_HELD_YT and len(held_ch) >= 45:
            break
        held_ch.append(c)
        n_held += min(PER_CHANNEL_HELD, len(by_ch[c]))
    held_pool = []
    for c in held_ch:
        vids = sorted(by_ch[c], key=lambda x: x["id"])
        r.shuffle(vids)
        held_pool += vids[:PER_CHANNEL_HELD]
    r.shuffle(held_pool)
    held_yt = sorted(held_pool[:N_HELD_YT], key=lambda x: x["id"])
    hs = set(held_ch)
    train_pool = []
    for c in [c for c in chans if c not in hs]:
        vids = sorted(by_ch[c], key=lambda x: x["id"])
        r.shuffle(vids)
        train_pool += vids[:PER_CHANNEL_TRAIN]
    r.shuffle(train_pool)
    dev = train_pool[:N_DEV]
    train_yt = train_pool[N_DEV : N_DEV + N_TRAIN_YT]

    meetings = sorted(C.read_jsonl(EP1_MEETINGS), key=lambda x: x["mid"])
    tr_m = [m for m in meetings if m["split"] == "train"]
    ev_m = [m for m in meetings if m["split"] != "train"]
    r.shuffle(tr_m)
    r.shuffle(ev_m)
    train_mt = []
    for m in tr_m:
        train_mt += meeting_windows(m, r, 2 if m["source"] != "mb" else 1)
        if len(train_mt) >= N_TRAIN_MEET:
            break
    held_mt, used = [], {}
    for m in ev_m:  # a mix of sources: at most 8 per source
        if used.get(m["source"], 0) >= 8:
            continue
        ws = meeting_windows(m, r, 1)
        if ws:
            held_mt.append(ws[0])
            used[m["source"]] = used.get(m["source"], 0) + 1
        if len(held_mt) >= N_HELD_MEET:
            break
    held = held_yt + held_mt
    assert not {i["channel"] for i in held_yt} & {i["channel"] for i in train_yt + dev}
    C.write_jsonl(WORK / "train_items.jsonl", train_yt + train_mt[:N_TRAIN_MEET])
    C.write_jsonl(WORK / "dev_items.jsonl", dev)
    C.write_jsonl(WORK / "heldout_items_unlabelled.jsonl", held)
    meta = {"ytseg_eligible": len(yt), "channels": len(chans), "held_channels": len(held_ch),
            "held_yt": len(held_yt), "held_meetings": len(held_mt), "held_meeting_sources": used,
            "train_yt": len(train_yt), "train_meetings": min(len(train_mt), N_TRAIN_MEET), "dev": len(dev),
            "held_words_median": sorted(C.n_words(i) for i in held)[len(held) // 2]}  # fmt: skip
    (WORK / "split_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


def labels() -> None:
    rows = []
    for name in ("train_items", "dev_items", "heldout_items_unlabelled"):
        rows += C.read_jsonl(WORK / f"{name}.jsonl")
    jobs = [{"job": it["id"], "messages": C.label_messages(it), "max_tokens": 3000} for it in rows]
    C.write_jsonl(WORK / "label_jobs.jsonl", jobs)
    print(f"{len(jobs)} label jobs")


def gold() -> None:
    """Gold type = the type both labellers give (meetings: 'meeting' by source); gold mode = the mode both give.
    Items whose labellers disagree keep the first labeller's (the teacher's) label for training, flagged."""
    a = {r["job"]: C.parse_label(r["text"]) for r in C.read_jsonl(WORK / "labels_qwen.jsonl")}
    b = {r["job"]: C.parse_label(r["text"]) for r in C.read_jsonl(WORK / "labels_gptoss.jsonl")}
    stats = {}
    for name in ("train_items", "dev_items", "heldout_items_unlabelled"):
        out = []
        for it in C.read_jsonl(WORK / f"{name}.jsonl"):
            (ta, ma), (tb, mb) = a.get(it["id"], (None, None)), b.get(it["id"], (None, None))
            it["labels"] = {"qwen": [ta, ma], "gptoss": [tb, mb]}
            if it.get("type_known"):
                it["type"], it["type_agree"] = it["type_known"], True
            else:
                it["type"], it["type_agree"] = ta, (ta is not None and ta == tb)
            it["mode"], it["mode_agree"] = ma, (ma is not None and ma == mb)
            out.append(it)
        ok = [it for it in out if it["type"] and it["mode"]]
        stats[name] = {"n": len(out), "labelled": len(ok), "type_agree": sum(i["type_agree"] for i in out),
                       "mode_agree": sum(i["mode_agree"] for i in out),
                       "types": {t: sum(1 for i in ok if i["type"] == t) for t in C.TYPES},
                       "modes": {m: sum(1 for i in ok if i["mode"] == m) for m in C.MODES}}  # fmt: skip
        dest = HELD / "items.jsonl" if name.startswith("heldout") else WORK / f"{name}_gold.jsonl"
        C.write_jsonl(dest, ok)
    (WORK / "gold_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def teacher() -> None:
    rows = C.read_jsonl(WORK / "train_items_gold.jsonl") + C.read_jsonl(WORK / "dev_items_gold.jsonl")
    jobs = [{"job": it["id"], "messages": C.notes_messages(it, it["type"], it["mode"]), "max_tokens": 2500}
            for it in rows]  # fmt: skip
    C.write_jsonl(WORK / "teacher_jobs.jsonl", jobs)
    print(f"{len(jobs)} teacher jobs")


if __name__ == "__main__":
    {"items": items, "labels": labels, "gold": gold, "teacher": teacher}[sys.argv[1]]()
