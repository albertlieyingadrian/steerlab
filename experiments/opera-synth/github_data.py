"""The real-data arm: questions built from public GitHub issue and pull-request discussions (read-only).

    T=data/venv-tinker/bin/python
    $T github_data.py fetch      # closed issues/PRs with many comments, 2025-26, from REPOS -> data/real/raw/
    $T github_data.py build      # targets, writing samples, linked items and commits -> data/real/candidates.jsonl
    $T github_data.py facts      # context-bank facts from linked items, commits and other threads (data model)
    $T github_data.py annotate   # situation, the real comment's main point and stance (data model) + split

Read-only: only GET requests through `gh api`; nothing is ever posted. Privacy: bot accounts are dropped; any comment
with an email address, phone-like number or credential-like text is dropped from threads and never used as a target;
usernames are replaced by "Person A/B/..." per thread (the target's author is "the author"). Everything lands under
data/real/ (gitignored); the public note shows aggregates and short paraphrased examples only.

A question asks for a real author's next comment, given 4 of their earlier comments in the same repo as writing
samples, the thread so far (the opening post and up to the last 8 comments), and a context bank of 30-40 facts:
facts from issues and pull requests the thread links to and from the PR's commits, all dated before the comment
(relevant), plus facts from other threads in the same repo opened before it (irrelevant).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import time
from collections import Counter, defaultdict

from common import DATA, append_jsonl, extract_json, read_jsonl, write_jsonl

REPOS = [
    "scikit-learn/scikit-learn",
    "pandas-dev/pandas",
    "numpy/numpy",
    "matplotlib/matplotlib",
    "scipy/scipy",
    "pydata/xarray",
]
REAL = DATA / "real"
RAW = REAL / "raw"
SINCE = "2025-01-01T00:00:00Z"
PAGES = 4  # x 100 most-commented closed threads updated since SINCE, per repo
BOT = re.compile(
    r"(\[bot\]$|bot$|-bot$|^codecov|^github-actions|^meeseeksmachine|^lumberbot|^pre-commit|^dependabot)",
    re.IGNORECASE,
)
PII = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.-]+"  # email address
    r"|\+?\d[\d\s().-]{8,}\d"  # phone-like number runs
    r"|\b(?:password|passwd|api[_ -]?key|secret|token)\s*[:=]",  # credential-like text
    re.IGNORECASE,
)
MAINT = {"OWNER", "MEMBER", "COLLABORATOR"}


def gh(path: str):
    for attempt in range(5):
        r = subprocess.run(
            ["gh", "api", "-H", "Accept: application/vnd.github+json", path],
            check=False,
            capture_output=True,
            text=True,
        )
        if r.returncode == 0:
            return json.loads(r.stdout)
        if "rate limit" in r.stderr.lower():
            time.sleep(60)
            continue
        if "Not Found" in r.stderr:
            return None
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"gh api failed: {path}")


def is_bot(user: dict | None) -> bool:
    return not user or user.get("type") == "Bot" or bool(BOT.search(user.get("login", "")))


# ---------------------------------------------------------------------------------------------------- fetch
def cmd_fetch() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for repo in REPOS:
        out = RAW / (repo.replace("/", "__") + ".jsonl")
        done = {r["number"] for r in read_jsonl(out)}
        for page in range(1, PAGES + 1):
            items = (
                gh(
                    f"repos/{repo}/issues?state=closed&sort=comments&direction=desc&since={SINCE}"
                    f"&per_page=100&page={page}"
                )
                or []
            )
            for it in items:
                if it["number"] in done or it["created_at"] < "2024-07-01" or not 5 <= it["comments"] <= 80:
                    continue
                comments = []
                for cp in range(1, 4):
                    batch = gh(f"repos/{repo}/issues/{it['number']}/comments?per_page=100&page={cp}") or []
                    comments += batch
                    if len(batch) < 100:
                        break
                rec = {
                    "repo": repo,
                    "number": it["number"],
                    "is_pr": it.get("pull_request") is not None,
                    "title": it["title"],
                    "body": it.get("body") or "",
                    "created_at": it["created_at"],
                    "user": it["user"]["login"],
                    "user_is_bot": is_bot(it["user"]),
                    "author_association": it.get("author_association"),
                    "comments": [
                        {
                            "id": c["id"],
                            "user": c["user"]["login"] if c.get("user") else "",
                            "bot": is_bot(c.get("user")),
                            "assoc": c.get("author_association"),
                            "created_at": c["created_at"],
                            "body": c.get("body") or "",
                        }
                        for c in comments
                    ],
                }
                if rec["is_pr"]:
                    commits = gh(f"repos/{repo}/pulls/{it['number']}/commits?per_page=100") or []
                    rec["commits"] = [
                        {
                            "date": c["commit"]["author"]["date"],
                            "message": c["commit"]["message"][:400],
                        }
                        for c in commits
                    ]
                append_jsonl(out, [rec])
                done.add(it["number"])
            print(f"{repo} page {page}: {len(done)} threads", flush=True)


# ---------------------------------------------------------------------------------------------------- build
def words(t: str) -> int:
    return len(t.split())


def code_share(t: str) -> float:
    code = sum(len(m) for m in re.findall(r"```.*?```", t, re.DOTALL))
    return code / max(1, len(t))


def clean(text: str, names: dict[str, str]) -> str:
    """Drop quoted replies and HTML comments, cut long code blocks, replace @mentions and known logins."""
    t = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    t = "\n".join(line for line in t.splitlines() if not line.lstrip().startswith(">"))
    t = re.sub(r"```[^`]{600,}?```", "```[long code block omitted]```", t, flags=re.DOTALL)
    t = re.sub(r"@([A-Za-z0-9-]+)", lambda m: "@" + names.get(m.group(1).lower(), "someone"), t)
    for login, alias in names.items():
        if len(login) >= 3:
            t = re.sub(rf"\b{re.escape(login)}\b", alias, t, flags=re.IGNORECASE)
    return t.strip()


def role(assoc: str | None) -> str:
    return "maintainer" if assoc in MAINT else ("contributor" if assoc == "CONTRIBUTOR" else "user")


def alias(i: int) -> str:
    return f"Person {chr(65 + i % 26)}" + ("" if i < 26 else str(i // 26))


_REF_CACHE: dict = {}


def fetch_ref(repo: str, number: int) -> dict | None:
    """A linked issue or pull request outside the fetched set (title, body, date), cached in raw/linked.jsonl."""
    path = RAW / "linked.jsonl"
    if not _REF_CACHE:
        for r in read_jsonl(path):
            _REF_CACHE[(r["repo"], r["number"])] = r
    key = (repo, number)
    if key not in _REF_CACHE:
        it = gh(f"repos/{repo}/issues/{number}")
        rec = {"repo": repo, "number": number, "missing": it is None}
        if it:
            rec.update(
                {
                    "title": it["title"],
                    "body": it.get("body") or "",
                    "created_at": it["created_at"],
                }
            )
        append_jsonl(path, [rec])
        _REF_CACHE[key] = rec
    r = _REF_CACHE[key]
    return None if r.get("missing") else r


def cmd_build() -> None:
    threads = [t for f in sorted(RAW.glob("*__*.jsonl")) for t in read_jsonl(f)]
    by_ref = {(t["repo"], t["number"]): t for t in threads}
    history = defaultdict(list)  # every human comment in the corpus, by (repo, login), for writing samples
    for t in threads:
        for c in t["comments"]:
            if not c["bot"] and not PII.search(c["body"]):
                history[(t["repo"], c["user"])].append((c["created_at"], c["body"], t["number"]))
    rng = random.Random(0)
    out, stats = [], Counter()
    for t in threads:
        if t["user_is_bot"] or PII.search(t["body"]):
            stats["threads dropped (bot opener or personal data)"] += 1
            continue
        comments = [c for c in t["comments"] if not c["bot"] and not PII.search(c["body"])]
        stats["comments dropped (bot or personal data)"] += len(t["comments"]) - len(comments)
        stats["comments kept"] += len(comments)
        cands = []
        for i, c in enumerate(comments):
            if i < 2 or not 15 <= words(clean(c["body"], {})) <= 180 or code_share(c["body"]) > 0.4:
                continue
            if comments[i - 1]["user"] == c["user"]:
                continue
            earlier = sorted(
                (
                    h
                    for h in history[(t["repo"], c["user"])]
                    if h[0] < c["created_at"] and h[2] != t["number"] and 8 <= words(h[1]) <= 150
                ),
                reverse=True,
            )
            if len(earlier) >= 4:
                cands.append((i, c, earlier[:4]))
        if not cands:
            continue
        i, c, earlier = rng.choice(cands)  # one target per thread
        prior = comments[:i]
        names: dict[str, str] = {}
        for login in [t["user"], *[x["user"] for x in comments]]:
            if login.lower() not in names and login != c["user"]:
                names[login.lower()] = alias(len(names))
        names[c["user"].lower()] = "the author"
        shown = prior[-8:]
        thread = [
            {
                "speaker": names.get(t["user"].lower(), "someone"),
                "text": clean(t["body"][:3000], names),
            }
        ]
        if len(prior) > len(shown):
            thread.append(
                {
                    "speaker": "-",
                    "text": f"[{len(prior) - len(shown)} earlier comments omitted]",
                }
            )
        thread += [
            {
                "speaker": names.get(p["user"].lower(), "someone"),
                "text": clean(p["body"][:2000], names),
            }
            for p in shown
        ]
        refs = set()
        for txt in [t["body"], *[p["body"] for p in prior]]:
            refs |= {int(n) for n in re.findall(r"(?<![\w/])#(\d{3,6})\b", txt)}
        refs.discard(t["number"])
        linked = []
        for n in sorted(refs):
            item = by_ref.get((t["repo"], n)) or fetch_ref(t["repo"], n)
            if item and item["created_at"] < c["created_at"] and not PII.search(item["body"] or ""):
                linked.append(item)
            if len(linked) == 4:
                break
        commits = [m for m in t.get("commits", []) if m["date"] < c["created_at"]][-6:]
        out.append(
            {
                "qid": f"r{len(out) + 1:04d}",
                "repo": t["repo"],
                "number": t["number"],
                "is_pr": t["is_pr"],
                "title": t["title"],
                "author_login": c["user"],
                "author_role": role(c["assoc"]),
                "created_at": c["created_at"],
                "thread": thread,
                "samples": [clean(h[1], names)[:600] for h in earlier],
                "real": clean(c["body"], names),
                "linked": [
                    {
                        "number": x["number"],
                        "title": x["title"],
                        "body": x["body"][:2500],
                    }
                    for x in linked
                ],
                "commits": commits,
            }
        )
        stats["targets (one per thread)"] += 1
    write_jsonl(REAL / "candidates.jsonl", out)
    print(json.dumps(dict(stats)), f"threads {len(threads)}")
    (REAL / "build_stats.json").write_text(json.dumps({**dict(stats), "threads": len(threads)}, indent=1))


# ---------------------------------------------------------------------------------------------------- facts
FACTS_PROMPT = """Below is an item from the {repo} project's issue tracker or commit log. Write {k} short, specific, \
true statements a project member could know from it (what was proposed or decided, numbers, versions, errors, \
functions involved). Use no usernames or personal names. One fact per line, no numbering.

{kind}: {title}
{body}"""


def cmd_facts() -> None:
    from serve import chat

    cands = read_jsonl(REAL / "candidates.jsonl")
    threads = {(t["repo"], t["number"]): t for f in sorted(RAW.glob("*__*.jsonl")) for t in read_jsonl(f)}
    cache_path = REAL / "fact_cache.jsonl"
    cache = {r["key"]: r["facts"] for r in read_jsonl(cache_path)}
    jobs = {}
    for c in cands:
        for x in c["linked"]:
            jobs[f"{c['repo']}#{x['number']}"] = (
                "Issue or pull request",
                x["title"],
                x["body"],
                c["repo"],
                3,
            )
        for m in c["commits"]:
            jobs[f"{c['repo']}@{c['number']}@{m['date']}"] = (
                "Commit",
                m["message"].split("\n")[0],
                m["message"],
                c["repo"],
                1,
            )
    for (
        (repo, num),
        t,
    ) in threads.items():  # every thread's opening post: the pool of irrelevant facts
        if not PII.search(t["body"]):
            jobs.setdefault(
                f"{repo}#{num}",
                ("Issue or pull request", t["title"], t["body"][:2500], repo, 3),
            )
    todo = [k for k in jobs if k not in cache]
    items = [
        {
            "messages": [
                {
                    "role": "user",
                    "content": FACTS_PROMPT.format(
                        repo=jobs[k][3],
                        k=jobs[k][4],
                        kind=jobs[k][0],
                        title=jobs[k][1],
                        body=clean(jobs[k][2], {}),
                    ),
                }
            ],
            "max_tokens": 300,
            "temperature": 0.0,
        }
        for k in todo
    ]
    for i in range(0, len(items), 400):
        rows = chat("qwen", items[i : i + 400], stage="real-facts", chunk=400)
        recs = []
        for k, r in zip(todo[i : i + 400], rows, strict=True):
            facts = [re.sub(r"^[-*\d.)\s]+", "", x).strip() for x in r["texts"][0].splitlines()]
            recs.append(
                {
                    "key": k,
                    "facts": [f for f in facts if 4 <= len(f.split()) <= 40 and not PII.search(f)][:4],
                }
            )
        append_jsonl(cache_path, recs)
        print(f"facts {i + len(recs)}/{len(items)}", flush=True)


# ---------------------------------------------------------------------------------------------------- annotate
ANNOTATE = """A real comment from a public {repo} thread is shown with the thread before it and the facts its \
author could know. Say what the comment does.

Thread:
{thread}

Facts the author could know (ids):
{bank}

The comment:
<<<
{real}
>>>

Return JSON only: {{"situation": "one or two neutral sentences on what is going on in the thread and why the next \
reply matters, without hinting at what the comment says", "main_point": "one sentence: the point the comment makes", \
"stance": "suggest|defer|decide|ask|inform|push back|agree"}}"""


def measured_style(samples: list[str]) -> dict:
    ws = sorted(words(s) for s in samples)

    def lowercase(s):
        letters = [ch for ch in s if ch.isalpha()]
        return bool(letters) and sum(ch.isupper() for ch in letters) / len(letters) < 0.02

    bullets = sum(1 for s in samples if re.search(r"^\s*(?:[-*•]|\d+[.)])\s+", s, re.MULTILINE))
    emoji = sum(1 for s in samples if re.search("[\U0001f300-\U0001faff☀-➿]", s))
    return {
        "casing": "lower" if sum(map(lowercase, samples)) >= 3 else "sentence",
        "words": max(10, ws[len(ws) // 2]),
        "bullets": "often" if bullets >= 2 else ("rarely" if bullets == 1 else "never"),
        "emoji": "sometimes" if emoji else "none",
    }


def thread_text_real(q: dict) -> str:
    return "\n".join(f"[{m['speaker']}] {m['text']}" for m in q["thread"])


def cmd_annotate(n_train: int, n_val: int, n_test: int) -> None:
    from serve import chat

    cands = read_jsonl(REAL / "candidates.jsonl")
    cache = {r["key"]: r["facts"] for r in read_jsonl(REAL / "fact_cache.jsonl")}
    by_repo = defaultdict(list)
    for c in cands:
        by_repo[c["repo"]].append(c)
    opening = {(t["repo"], t["number"]): t["created_at"] for f in sorted(RAW.glob("*__*.jsonl")) for t in read_jsonl(f)}
    qs, stats = [], Counter()
    for c in cands:
        rel = [f for x in c["linked"] for f in cache.get(f"{c['repo']}#{x['number']}", [])]
        rel += [f for m in c["commits"] for f in cache.get(f"{c['repo']}@{c['number']}@{m['date']}", [])]
        rel = rel[:14]
        pool = [
            f
            for (repo, num), created in opening.items()
            if repo == c["repo"]
            and num != c["number"]
            and created < c["created_at"]
            and (repo, num) not in {(c["repo"], x["number"]) for x in c["linked"]}
            for f in cache.get(f"{repo}#{num}", [])
        ]
        if len(rel) < 2:
            stats["dropped: fewer than 2 relevant facts"] += 1
            continue
        if len(pool) < 30:
            stats["dropped: too few earlier threads for the bank"] += 1
            continue
        r2 = random.Random(c["qid"])
        n = r2.randint(30, 40)
        pool = list(dict.fromkeys(pool))  # unique facts only
        facts = [(f, True) for f in rel] + [(f, False) for f in r2.sample(pool, min(len(pool), n - len(rel)))]
        r2.shuffle(facts)
        bank = [{"id": f"F{i + 1:02d}", "text": f} for i, (f, _) in enumerate(facts)]
        qs.append(
            {
                "qid": c["qid"],
                "repo": c["repo"],
                "author": "the author",
                "author_role": c["author_role"],
                "author_owns": [c["repo"]] if c["author_role"] == "maintainer" else [],
                "project": c["repo"],
                "channel": f"{c['repo'].split('/')[1]} {'pull request' if c['is_pr'] else 'issue'}",
                "thread": c["thread"],
                "samples": c["samples"],
                "style": measured_style(c["samples"]),
                "bank": bank,
                "bank_ids": [b["id"] for b in bank],
                "relevant_ids": [b["id"] for b, (_, is_rel) in zip(bank, facts, strict=True) if is_rel],
                "real": c["real"],
                "created_at": c["created_at"],
            }
        )
    items = [
        {
            "messages": [
                {
                    "role": "user",
                    "content": ANNOTATE.format(
                        repo=q["repo"],
                        thread=thread_text_real(q),
                        bank="\n".join(f"{b['id']}. {b['text']}" for b in q["bank"]),
                        real=q["real"],
                    ),
                }
            ],
            "max_tokens": 400,
            "temperature": 0.0,
        }
        for q in qs
    ]
    rows = chat("qwen", items, stage="real-annotate", chunk=400)
    keep = []
    for q, r in zip(qs, rows, strict=True):
        obj = extract_json(r["texts"][0])
        if isinstance(obj, dict) and obj.get("situation") and obj.get("main_point") and obj.get("stance"):
            keep.append(
                {
                    **q,
                    "situation": obj["situation"],
                    "main_point": obj["main_point"],
                    "stance": obj["stance"],
                    "used_ids": [],
                }
            )
        else:
            stats["dropped: annotation failed"] += 1
    random.Random(0).shuffle(keep)
    need = n_train + n_val + n_test
    keep = keep[:need]
    for i, q in enumerate(keep):
        q["split"] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    write_jsonl(REAL / "questions.jsonl", keep)
    stats_out = {
        **dict(stats),
        "questions": len(keep),
        "splits": dict(Counter(q["split"] for q in keep)),
        "repos": dict(Counter(q["repo"] for q in keep)),
        "roles": dict(Counter(q["author_role"] for q in keep)),
    }
    (REAL / "annotate_stats.json").write_text(json.dumps(stats_out, indent=1))
    print(json.dumps(stats_out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "build", "facts", "annotate"])
    ap.add_argument("--train", type=int, default=186)
    ap.add_argument("--val", type=int, default=50)
    ap.add_argument("--test", type=int, default=400)
    a = ap.parse_args()
    if a.cmd == "annotate":
        cmd_annotate(a.train, a.val, a.test)
    else:
        {"fetch": cmd_fetch, "build": cmd_build, "facts": cmd_facts}[a.cmd]()


if __name__ == "__main__":
    main()
