"""Every Inkling-2-Mini step on Tinker's free tier, in the original's recipe (their code, released with the model card):

    T=data/venv-tinker/bin/python
    $T tinker_runs.py classify                     # base Inkling: is it a promo, and for which product?
    $T tinker_runs.py briefs --kind theirs         # their brief prompt, from the real script (make_briefs.py)
    $T tinker_runs.py briefs --kind ours           # our brief prompt, from product + creator info only (no script)
    $T tinker_runs.py judge --name views           # views judge, same-brand pairs (train_judge.py); epoch by validation
    $T tinker_runs.py judge --name views_norm      # views judge, brand-normalised pairs
    $T tinker_runs.py judge --name likes           # likes-per-view judge, same-brand pairs
    $T tinker_runs.py judge_eval                   # every judge + base Inkling on held-out-brand test pairs
    $T tinker_runs.py sft --kind theirs            # writer round 1 (train_writer.py)
    $T tinker_runs.py mine --kind theirs           # 8 drafts per weak training brief, filtered (first_round3.py)
    $T tinker_runs.py joint --kind theirs          # writer round 3: fresh LoRA on strong scripts + winners x2
    $T tinker_runs.py gen --arm r3_theirs --kind theirs   # 8 drafts per test brief -> data/drafts/<arm>_<kind>.jsonl
    $T tinker_runs.py score --arm r3_theirs --kind theirs # logic gate + views judge + likes judge on every draft

Hyperparameters are theirs: LoRA r32; writer 3 epochs, batch 16, lr 9e-5 decaying linearly to 2.25e-5, loss on the
script tokens; judge batch 32, lr 1e-4 (we save after each of up to 3 epochs and keep the one with the best
validation Brier score: their 1 epoch is one of the candidates). Drafts: temperature 0.8, effort 0. Samples with
n > 1 are drawn unseeded (a seed with num_samples > 1 returns identical samples). The key is read from the lab's .env
into the environment and never printed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time

from common import (
    BRIEF_OURS,
    BRIEF_THEIRS,
    CHOICE_DESC,
    DATA,
    FREE_MINI,
    RESULTS,
    VIDEOS,
    WRITER_SYSTEM,
    briefs,
    broken,
    judge_text,
    logic_gate_text,
    read_jsonl,
    scripts,
    write_jsonl,
)


def _load_key() -> None:
    if os.environ.get("TINKER_API_KEY"):
        return
    from dotenv import dotenv_values

    here = DATA.parent
    for d in [here, *here.parents]:
        if (d / ".env").exists() and dotenv_values(d / ".env").get("TINKER_API_KEY"):
            os.environ["TINKER_API_KEY"] = dotenv_values(d / ".env")["TINKER_API_KEY"]
            return
    raise SystemExit("TINKER_API_KEY not found")


_load_key()
import numpy as np  # noqa: E402
import tinker  # noqa: E402
from tinker_cookbook import model_info, renderers  # noqa: E402
from tinker_cookbook.recipes.decisions import (  # noqa: E402
    Decision,
    DecisionRenderer,
    decision_choice_datums,
    sample_decision,
)
from tinker_cookbook.renderers import TrainOnWhat  # noqa: E402
from tinker_cookbook.supervised.common import datum_from_model_input_weights  # noqa: E402
from tinker_cookbook.tokenizer_utils import get_tokenizer  # noqa: E402

TDIR = DATA / "tinker"
PATHS = TDIR / "paths.json"
DRAFTS = DATA / "drafts"
LEDGER = RESULTS / "spend_tinker.jsonl"
R = renderers.get_renderer(
    model_info.get_recommended_renderer_name(FREE_MINI),
    get_tokenizer(FREE_MINI),
    model_name=FREE_MINI,
)
DECIDER = DecisionRenderer(R)
STOP = R.get_stop_sequences()
WRITER = {"epochs": 3, "batch": 16, "lr": 9e-5, "rank": 32, "max_tokens": 2048}
JUDGE = {"max_epochs": 3, "batch": 32, "lr": 1e-4, "rank": 32}
DRAFT = {"n": 8, "temp": 0.8, "max_tokens": 2500, "base_max_tokens": 4000}
MINE = {"briefs": 250, "gate": 0.7, "min_judge": 0.6}
PAR = 8


# ---------------------------------------------------------------------------------------------- bookkeeping
def paths() -> dict:
    return json.loads(PATHS.read_text()) if PATHS.exists() else {}


def set_path(name: str, **kw) -> None:
    import fcntl

    PATHS.parent.mkdir(parents=True, exist_ok=True)
    with (TDIR / "paths.lock").open("w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        p = paths()
        p[name] = {**p.get(name, {}), **kw}
        tmp = PATHS.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(p, indent=1))
        os.replace(tmp, PATHS)
        fcntl.flock(fh, fcntl.LOCK_UN)


def ledger(stage: str, **kw) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage": stage,
        "base": FREE_MINI,
    }
    with LEDGER.open("a") as fh:
        fh.write(json.dumps({**row, "tier": "free", "usd": 0.0, **kw}) + "\n")


async def retry(make_call, tries: int = 5):
    for attempt in range(tries):
        try:
            return await make_call()
        except Exception as e:
            if attempt == tries - 1:
                raise
            print(f"  retry {attempt + 1}: {type(e).__name__}: {str(e)[:120]}", flush=True)
            await asyncio.sleep(5 * (attempt + 1))


# ---------------------------------------------------------------------------------------------- sampling
def gen_prompt(system: str, user: str):
    return R.build_generation_prompt(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        effort=0.0,
    )


async def sample(client, system: str, user: str, n: int, temp: float, max_tokens: int) -> list[dict]:
    params = tinker.SamplingParams(max_tokens=max_tokens, temperature=temp, stop=STOP)
    resp = await retry(
        lambda: client.sample_async(prompt=gen_prompt(system, user), num_samples=n, sampling_params=params)
    )
    out = []
    for s in resp.sequences:
        msg, ok = R.parse_response(s.tokens)
        text = renderers.get_text_content(msg).strip() if ok else ""
        out.append({"text": text, "finished": bool(ok), "n_tokens": len(s.tokens)})
    return out


async def decide(client, text: str, choices: list[tuple[str, str]]) -> dict[str, float]:
    rendering = DECIDER.render(Decision(text, choices))
    return await retry(lambda: sample_decision(client, rendering))


def pair_choices(target: str) -> list[tuple[str, str]]:
    return [
        ("A", f"Video A {CHOICE_DESC[target]}"),
        ("B", f"Video B {CHOICE_DESC[target]}"),
    ]


async def p_beats(judge, target: str, brand: str, draft: str, real: str) -> dict:
    """writer_common.py p_beats_original: the judge's chance that `draft` beats the real script, asked both ways round
    (empty captions, the brand on both sides, as theirs)."""

    def pair(a, b):
        return {
            "brand_a": brand,
            "title_a": "",
            "script_a": a,
            "brand_b": brand,
            "title_b": "",
            "script_b": b,
        }

    ch = pair_choices(target)
    first = await decide(judge, judge_text(pair(draft, real), target), ch)
    second = await decide(judge, judge_text(pair(real, draft), target), ch)
    return {
        "p": (first["A"] + second["B"]) / 2,
        "p_first": first["A"],
        "p_second": second["B"],
    }


async def p_on_brief(base, brief: str, draft: str) -> float:
    ch = [
        ("yes", "Makes sense and fits the brief"),
        ("no", "Nonsense, off-topic, or wrong product"),
    ]
    return (await decide(base, logic_gate_text(brief, draft), ch))["yes"]


# ---------------------------------------------------------------------------------------------- classify
PROMO_Q = (
    "Here is a YouTube Short.\n\nTitle: {title}\nChannel: {channel}\nDescription: {desc}\n\nTranscript: {tr}\n\n"
    "Is this video a creator promoting, reviewing, recommending or demonstrating a specific app or product "
    "(an ad, a sponsored video or organic user-generated content about it), rather than content that is not about "
    "an app or product?"
)
BRAND_SYS = "You read a short video's details and name the one app or product it promotes. Reply with the name only."
BRAND_Q = (
    "Title: {title}\nDescription: {desc}\n\nTranscript: {tr}\n\n"
    "Which app or product does this video promote? If none, reply NONE."
)


async def cmd_classify() -> None:
    vids = read_jsonl(VIDEOS)
    out_path = DATA / "classified.jsonl"
    done = {r["id"]: r for r in read_jsonl(out_path)}
    todo = [v for v in vids if v["id"] not in done]
    base = await tinker.ServiceClient().create_sampling_client_async(base_model=FREE_MINI)
    sem = asyncio.Semaphore(PAR)
    promo_choices = [
        ("yes", "Promotes or reviews an app or product"),
        ("no", "Not about an app or product"),
    ]

    async def one(v):
        fill = {
            "title": v["title"],
            "channel": v["channel"],
            "desc": (v["description"] or "")[:500],
            "tr": v["transcript"][:2000],
        }
        async with sem:
            p = await decide(base, PROMO_Q.format(**fill), promo_choices)
            outs = await sample(base, BRAND_SYS, BRAND_Q.format(**fill), 1, 0.0, 600)
        name = outs[0]["text"].strip().strip(".").strip('"')[:60]
        return {"id": v["id"], "p_promo": p["yes"], "brand_named": name}

    rows = await asyncio.gather(*[one(v) for v in todo])
    for r in rows:
        done[r["id"]] = r
    write_jsonl(out_path, list(done.values()))
    ledger("classify", calls=len(rows) * 2)
    print(f"classified {len(rows)}; promo (p>=0.5): {sum(r['p_promo'] >= 0.5 for r in done.values())}/{len(done)}")


# ---------------------------------------------------------------------------------------------- briefs
def good_brief(b: str | None) -> bool:
    return bool(b) and b.startswith("Product:") and "<|" not in b and len(b.split()) <= 60


def brief_user(s: dict, kind: str) -> str:
    if kind == "theirs":  # make_briefs.py, word for word
        return f"Product/brand: {s['brand']}\nCaption: {s['title']}\n\nScript:\n{s['script'][:2500]}"
    followers = (
        f"{s['channel_followers']:,} subscribers"
        if s.get("channel_followers")
        else (s.get("channel_followers_text") or "unknown size")
    )
    return f"Product/brand: {s['brand']}\nCreator channel: {s['channel']} ({followers})\nVideo title: {s['title']}"


async def cmd_briefs(kind: str) -> None:
    rows = scripts()
    out_path = DATA / f"briefs_{kind}.jsonl"
    done = {b["id"]: b for b in read_jsonl(out_path) if good_brief(b["brief"])}
    todo = [s for s in rows if s["id"] not in done]
    base = await tinker.ServiceClient().create_sampling_client_async(base_model=FREE_MINI)
    sem = asyncio.Semaphore(PAR)
    system = BRIEF_THEIRS if kind == "theirs" else BRIEF_OURS

    async def one(s):
        async with sem:
            for temp in (0.3, 0.7):  # their second try if the first answer is unusable
                outs = await sample(base, system, brief_user(s, kind), 1, temp, 1500)
                ans = " ".join(outs[0]["text"].split())
                if "Product:" in ans:
                    ans = ans[ans.index("Product:") :]
                if good_brief(ans):
                    return {"id": s["id"], "brief": ans}
        return None

    got = [b for b in await asyncio.gather(*[one(s) for s in todo]) if b]
    for b in got:
        done[b["id"]] = b
    write_jsonl(out_path, list(done.values()))
    ledger(f"briefs-{kind}", calls=len(todo))
    print(f"{kind} briefs: {len(done)} of {len(rows)} scripts")


# ---------------------------------------------------------------------------------------------- judges
def judge_pairs(name: str, split: str) -> list[dict]:
    return read_jsonl(DATA / "pairs" / f"{name}_{split}.jsonl")


def target_of(name: str) -> str:
    return "likes" if name.startswith("likes") else "views"


async def judge_probs(client, pairs: list[dict], target: str) -> list[float]:
    sem = asyncio.Semaphore(PAR * 2)
    ch = pair_choices(target)

    async def one(p):
        async with sem:
            return (await decide(client, judge_text(p, target), ch))[p["winner"]]

    return list(await asyncio.gather(*[one(p) for p in pairs]))


async def cmd_judge(name: str) -> None:
    target = target_of(name)
    train, val = judge_pairs(name, "train"), judge_pairs(name, "val")
    examples = [(Decision(judge_text(p, target), pair_choices(target)), p["winner"]) for p in train]
    datums = decision_choice_datums(DECIDER, examples)
    svc = tinker.ServiceClient()
    tc = await svc.create_lora_training_client_async(base_model=FREE_MINI, rank=JUDGE["rank"])
    steps_per_epoch = len(datums) // JUDGE["batch"]
    log, best, step = [], None, 0
    for epoch in range(1, JUDGE["max_epochs"] + 1):
        order = list(range(len(datums)))
        random.Random(epoch - 1).shuffle(order)
        losses = []
        for s in range(steps_per_epoch):
            batch = [datums[i] for i in order[s * JUDGE["batch"] : (s + 1) * JUDGE["batch"]]]
            fb = await tc.forward_backward_async(batch, "cross_entropy")
            opt = await tc.optim_step_async(tinker.AdamParams(learning_rate=JUDGE["lr"]))
            res = await fb
            await opt
            lp = np.concatenate([o["logprobs"].tolist() for o in res.loss_fn_outputs])
            w = np.concatenate([d.loss_fn_inputs["weights"].tolist() for d in batch])
            losses.append(float(-np.dot(lp, w) / w.sum()))
            step += 1
        samp = await (await tc.save_weights_for_sampler_async(name=f"ugc-judge-{name}-e{epoch}"))
        client = await svc.create_sampling_client_async(model_path=samp.path)
        pv = await judge_probs(client, val, target)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_acc": float(np.mean([x > 0.5 for x in pv])),
            "val_brier": float(np.mean([(1 - x) ** 2 for x in pv])),
            "path": samp.path,
        }
        log.append(row)
        print(json.dumps(row), flush=True)
        if best is None or row["val_brier"] < best["val_brier"]:
            best = row
    set_path(
        f"judge_{name}",
        sampler=best["path"],
        epoch=best["epoch"],
        n_train=len(train),
        n_val=len(val),
    )
    (RESULTS / "judges").mkdir(parents=True, exist_ok=True)
    summary = {
        "n_train": len(train),
        "n_val": len(val),
        "steps": step,
        "chosen_epoch": best["epoch"],
        "log": [{k: v for k, v in r.items() if k != "path"} for r in log],
    }
    (RESULTS / "judges" / f"train_{name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    ledger(f"judge-{name}", steps=step, pairs=len(train))


async def cmd_judge_eval() -> None:
    """Every Tinker judge (and base Inkling) on every held-out test pair set; per-pair probabilities saved."""
    svc = tinker.ServiceClient()
    base = await svc.create_sampling_client_async(base_model=FREE_MINI)
    p = paths()
    out = {}
    for name in ("views", "views_norm", "likes"):
        test = judge_pairs(name, "test")
        if not test:
            continue
        target = target_of(name)
        models = {"base": base}
        for jn in ("views", "views_norm", "likes"):
            if f"judge_{jn}" in p and target_of(jn) == target:
                models[jn] = await svc.create_sampling_client_async(model_path=p[f"judge_{jn}"]["sampler"])
        for mname, client in models.items():
            probs = await judge_probs(client, test, target)
            out[f"{name}|{mname}"] = [
                {
                    "pair": i,
                    "brand": t["brand_a"],
                    "brand_b": t["brand_b"],
                    "p_right": x,
                }
                for i, (t, x) in enumerate(zip(test, probs, strict=True))
            ]
            print(
                name,
                mname,
                f"acc {np.mean([x > 0.5 for x in probs]):.3f} n={len(probs)}",
                flush=True,
            )
    (RESULTS / "judges").mkdir(parents=True, exist_ok=True)
    (RESULTS / "judges" / "tinker_test_probs.json").write_text(json.dumps(out) + "\n")
    ledger("judge-eval", calls=sum(len(v) for v in out.values()))


# ---------------------------------------------------------------------------------------------- writer
def sft_datum(brief: str, script: str):
    convo = [
        {"role": "system", "content": WRITER_SYSTEM},
        {"role": "user", "content": f"Brief: {brief}"},
        {"role": "assistant", "content": script},
    ]
    mi, w = R.build_supervised_example(convo, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE, effort=0.0)
    return datum_from_model_input_weights(mi, w, max_length=WRITER["max_tokens"], reduction="mean")


async def train_writer(examples: list[tuple[str, str]], name: str) -> str:
    """train_writer.py train_sft: fresh LoRA, 3 passes, batch 16, lr 9e-5 * (1 - 0.75 * step / total)."""
    datums = [sft_datum(b, s) for b, s in examples]
    tc = await tinker.ServiceClient().create_lora_training_client_async(base_model=FREE_MINI, rank=WRITER["rank"])
    spe = len(datums) // WRITER["batch"]
    total = spe * WRITER["epochs"]
    step = 0
    for epoch in range(WRITER["epochs"]):
        order = list(range(len(datums)))
        random.Random(epoch).shuffle(order)
        losses = []
        for k in range(spe):
            batch = [datums[i] for i in order[k * WRITER["batch"] : (k + 1) * WRITER["batch"]]]
            lr = WRITER["lr"] * (1 - 0.75 * step / total)
            fb = await tc.forward_backward_async(batch, "cross_entropy")
            opt = await tc.optim_step_async(tinker.AdamParams(learning_rate=lr))
            res = await fb
            await opt
            lp = np.concatenate([o["logprobs"].tolist() for o in res.loss_fn_outputs])
            w = np.concatenate([d.loss_fn_inputs["weights"].tolist() for d in batch])
            losses.append(float(-np.dot(lp, w) / w.sum()))
            step += 1
        print(
            f"[{name}] pass {epoch + 1} steps {step}/{total} loss {np.mean(losses):.3f}",
            flush=True,
        )
    samp = await (await tc.save_weights_for_sampler_async(name=f"ugc-{name}"))
    ledger(name, steps=step, examples=len(datums))
    return samp.path


def strong_examples(kind: str) -> list[tuple[str, str]]:
    b = briefs(kind)
    return [(b[s["id"]], s["script"]) for s in scripts() if s["split"] == "train" and s["strong"] and s["id"] in b]


async def cmd_sft(kind: str) -> None:
    ex = strong_examples(kind)
    path = await train_writer(ex, f"r1-{kind}")
    set_path(f"r1_{kind}", sampler=path, n_examples=len(ex))
    print("saved", path)


async def cmd_mine(kind: str) -> None:
    """first_round3.py mine(): 8 drafts for each weak training brief -> not gibberish -> logic gate >= 0.7 -> views
    judge -> best per brief. Their bar (views judge >= 0.6) passed 0 of 168 drafts in our pilot because our views
    judge is near chance, so (deviation, 2026-12-05, after the pilot) a brief's best gated draft is kept when its
    score is in the top quartile of all gated drafts' scores. Every gated draft's score is saved."""
    b = briefs(kind)
    pool = [s for s in scripts() if s["split"] == "train" and not s["strong"] and s["id"] in b]
    random.Random(1).shuffle(pool)
    pool = pool[: MINE["briefs"]]
    svc = tinker.ServiceClient()
    p = paths()
    base = await svc.create_sampling_client_async(base_model=FREE_MINI)
    writer = await svc.create_sampling_client_async(model_path=p[f"r1_{kind}"]["sampler"])
    judge = await svc.create_sampling_client_async(model_path=p["judge_views"]["sampler"])
    sem = asyncio.Semaphore(PAR)
    stats = {
        "briefs": len(pool),
        "drafts": 0,
        "unfinished": 0,
        "gibberish": 0,
        "off_brief": 0,
        "judge_no": 0,
    }

    async def one(s):
        brief = b[s["id"]]
        async with sem:
            outs = await sample(
                writer,
                WRITER_SYSTEM,
                f"Brief: {brief}",
                DRAFT["n"],
                DRAFT["temp"],
                DRAFT["max_tokens"],
            )
            drafts = [o["text"] for o in outs if o["text"]]
            clean = [d for d in drafts if not broken(d)]
            sense = await asyncio.gather(*[p_on_brief(base, brief, d) for d in clean])
            ok = [d for d, x in zip(clean, sense, strict=True) if x >= MINE["gate"]]
            sc = await asyncio.gather(*[p_beats(judge, "views", s["brand"], d, s["script"]) for d in ok])
        stats["drafts"] += len(outs)
        stats["unfinished"] += len(outs) - len(drafts)
        stats["gibberish"] += len(drafts) - len(clean)
        stats["off_brief"] += len(clean) - len(ok)
        stats["judge_no"] += sum(x["p"] < MINE["min_judge"] for x in sc)  # their bar, for the record
        return [{"id": s["id"], "brand": s["brand"], "brief": brief, "draft": d, "judge_score": x["p"]}
                for x, d in zip(sc, ok, strict=True)]  # fmt: skip

    gated = [r for rows in await asyncio.gather(*[one(s) for s in pool]) for r in rows]
    write_jsonl(DATA / "mine" / f"scored_{kind}.jsonl", gated)
    cut = float(np.percentile([r["judge_score"] for r in gated], 75)) if gated else 1.0
    best = {}
    for r in gated:
        if r["id"] not in best or r["judge_score"] > best[r["id"]]["judge_score"]:
            best[r["id"]] = r
    winners = sorted((r for r in best.values() if r["judge_score"] >= cut), key=lambda r: r["id"])
    stats.update(gated=len(gated), top_quartile_cut=round(cut, 4), winners=len(winners),
                 winner_share=round(len(winners) / max(len(pool), 1), 3),
                 score_quartiles=[round(float(q), 4) for q in np.percentile([r["judge_score"] for r in gated], [0, 25, 50, 75, 100])] if gated else [])  # fmt: skip  # noqa: E501
    write_jsonl(DATA / "mine" / f"winners_{kind}.jsonl", winners)
    (RESULTS / "mining").mkdir(parents=True, exist_ok=True)
    (RESULTS / "mining" / f"{kind}.json").write_text(json.dumps(stats, indent=1) + "\n")
    ledger(f"mine-{kind}", **stats)
    print(stats)


async def cmd_joint(kind: str) -> None:
    winners = read_jsonl(DATA / "mine" / f"winners_{kind}.jsonl")
    ex = strong_examples(kind) + [(w["brief"], w["draft"]) for w in winners] * 2
    path = await train_writer(ex, f"r3-{kind}")
    set_path(f"r3_{kind}", sampler=path, n_examples=len(ex), n_winners=len(winners))
    print("saved", path)


# ---------------------------------------------------------------------------------------------- eval drafts
def test_rows() -> list[dict]:
    return [s for s in scripts() if s["split"] == "test"]


async def cmd_gen(arm: str, kind: str) -> None:
    svc = tinker.ServiceClient()
    if arm == "base":
        client = await svc.create_sampling_client_async(base_model=FREE_MINI)
        max_tokens = DRAFT["base_max_tokens"]
    else:
        client = await svc.create_sampling_client_async(model_path=paths()[arm]["sampler"])
        max_tokens = DRAFT["max_tokens"]
    b = briefs(kind)
    rows = [s for s in test_rows() if s["id"] in b]
    sem = asyncio.Semaphore(PAR)

    async def one(s):
        async with sem:
            outs = await sample(
                client,
                WRITER_SYSTEM,
                f"Brief: {b[s['id']]}",
                DRAFT["n"],
                DRAFT["temp"],
                max_tokens,
            )
        return [{"id": s["id"], "k": k, **o} for k, o in enumerate(outs)]

    out = [r for rs in await asyncio.gather(*[one(s) for s in rows]) for r in rs]
    write_jsonl(DRAFTS / f"{arm}_{kind}.jsonl", out)
    ledger(
        f"gen-{arm}-{kind}",
        drafts=len(out),
        sample_tokens=sum(r["n_tokens"] for r in out),
    )
    print(
        f"{arm}/{kind}: {len(out)} drafts, finished {sum(r['finished'] for r in out)}, "
        f"empty {sum(not r['text'] for r in out)}"
    )


async def cmd_score(arm: str, kind: str) -> None:
    """Logic gate (base Inkling), views judge and likes judge for every draft against the real script, both orders.
    Works for any drafts file (Tinker, Modal, OpenAI, Claude arms) in data/drafts/<arm>_<kind>.jsonl."""
    drafts = read_jsonl(DRAFTS / f"{arm}_{kind}.jsonl")
    out_path = DATA / "scored" / f"{arm}_{kind}.jsonl"
    done = {(r["id"], r["k"]) for r in read_jsonl(out_path)}
    real = {s["id"]: s for s in scripts()}
    b = briefs(kind)
    svc = tinker.ServiceClient()
    p = paths()
    base = await svc.create_sampling_client_async(base_model=FREE_MINI)
    jv = await svc.create_sampling_client_async(model_path=p["judge_views"]["sampler"])
    jl = await svc.create_sampling_client_async(model_path=p["judge_likes"]["sampler"])
    sem = asyncio.Semaphore(PAR * 2)

    async def one(d):
        s = real[d["id"]]
        text = d["text"] or "(no answer)"
        async with sem:
            gate = await p_on_brief(base, b[d["id"]], text)
            v = await p_beats(jv, "views", s["brand"], text, s["script"])
            lk = await p_beats(jl, "likes", s["brand"], text, s["script"])
        return {
            "id": d["id"],
            "k": d["k"],
            "broken": broken(d["text"]),
            "gate": gate,
            "views": v["p"],
            "views_first": v["p_first"],
            "views_second": v["p_second"],
            "likes": lk["p"],
        }

    todo = [d for d in drafts if (d["id"], d["k"]) not in done]
    rows = await asyncio.gather(*[one(d) for d in todo])
    write_jsonl(out_path, read_jsonl(out_path) + list(rows))
    ledger(f"score-{arm}-{kind}", calls=len(rows) * 5)
    print(f"scored {len(rows)} drafts for {arm}/{kind}")


def main() -> None:
    ap = argparse.ArgumentParser()
    cmds = [
        "classify",
        "briefs",
        "judge",
        "judge_eval",
        "sft",
        "mine",
        "joint",
        "gen",
        "score",
    ]
    ap.add_argument("cmd", choices=cmds)
    ap.add_argument("--kind", default="theirs", choices=["theirs", "ours"])
    ap.add_argument("--name", default="views")
    ap.add_argument("--arm", default="")
    a = ap.parse_args()
    TDIR.mkdir(parents=True, exist_ok=True)
    fn = {
        "classify": cmd_classify,
        "briefs": lambda: cmd_briefs(a.kind),
        "judge": lambda: cmd_judge(a.name),
        "judge_eval": cmd_judge_eval,
        "sft": lambda: cmd_sft(a.kind),
        "mine": lambda: cmd_mine(a.kind),
        "joint": lambda: cmd_joint(a.kind),
        "gen": lambda: cmd_gen(a.arm, a.kind),
        "score": lambda: cmd_score(a.arm, a.kind),
    }[a.cmd]
    t0 = time.time()
    asyncio.run(fn())
    print(f"[{a.cmd}] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
