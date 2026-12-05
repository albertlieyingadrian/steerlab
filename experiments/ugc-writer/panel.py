"""Open-model baseline writer and the grading panel, on Tinker's paid models (no Modal: the original study ran
everything on Tinker). Every call is priced at Tinker's list price and logged in results/spend_tinker_paid.jsonl;
the run stops before a call that would take the total past CAP_USD.

    T=data/venv-tinker/bin/python
    $T panel.py write --kind theirs     # Qwen3.8-27B, no thinking: 8 drafts/brief -> data/drafts/qwen38_<kind>.jsonl
    $T panel.py known                   # panel accuracy on the held-out real pairs (views and likes), both orders
    $T panel.py grade                   # panel: P(best / first / length-matched draft beats the real one), both orders

Panel: NVIDIA Nemotron-3-Super-120B-A12B and DeepSeek-V4.1-Flash, thinking off; neither is from a family that writes
in the study (Inkling, Qwen, OpenAI, Anthropic). Each panel judge gets the same two-choice question as the trained
judges ("Which one got MORE views?", their prompt), rendered with tinker_cookbook's decision renderer, and the
probability of each letter is read in one scoring call; it never sees which side is generated. The panel is used only
for grading, never for selection or training. Prices (USD per million tokens, tinker-docs models.json, checked
2026-12-05): Qwen3.8-27B prefill $0.6975 / sample $5.595; Nemotron-3-Super prefill $0.57 / sample $1.44;
DeepSeek-V4.1-Flash prefill $0.60 / sample $3.60.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import tinker
import tinker_runs  # noqa: F401  (loads TINKER_API_KEY from the lab .env)
from common import (
    DATA,
    RESULTS,
    WHICH,
    WRITER_SYSTEM,
    briefs,
    draft_words,
    judge_text,
    read_jsonl,
    real_word_counts,
    scripts,
    select,
    write_jsonl,
)
from tinker_cookbook import renderers
from tinker_cookbook.recipes.decisions import (
    Decision,
    DecisionRenderer,
    sample_decision,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_runs import pair_choices, retry

CAP_USD = 10.0
LEDGER = RESULTS / "spend_tinker_paid.jsonl"
PAR = 16
# short name: (sampling base_model, tokenizer repo, renderer, prefill $/M, sample $/M)
MODELS = {
    "qwen38": ("Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B", "qwen3_8_disable_thinking", 0.6975, 5.595),
    "nemotron": ("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16", "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
                 "nemotron3_disable_thinking", 0.57, 1.44),
    "deepseek": ("deepseek-ai/DeepSeek-V4.1-Flash:peft:262144", "deepseek-ai/DeepSeek-V4.1-Flash",
                 "deepseekv4_1_disable_thinking", 0.60, 3.60),
}  # fmt: skip
WRITER = "qwen38"
PANEL = ["nemotron", "deepseek"]
DRAFT = {"n": 8, "temp": 0.8, "max_tokens": 2500}


def spent() -> float:
    return sum(r["usd"] for r in read_jsonl(LEDGER)) if LEDGER.exists() else 0.0


class Meter:
    """Token counts for one job; checked against the cap before each call, written to the ledger at the end."""

    def __init__(self, job: str, short: str):
        self.job, self.short = job, short
        self.prefill = self.sample = self.calls = 0
        self.base = spent()

    def usd(self) -> float:
        _, _, _, pp, sp = MODELS[self.short]
        return (self.prefill * pp + self.sample * sp) / 1e6

    def check(self) -> None:
        if self.base + self.usd() >= CAP_USD:
            raise SystemExit(f"Tinker paid cap ${CAP_USD:.0f} reached ({self.job}: ${self.base + self.usd():.2f})")

    def add(self, prefill: int, sample: int) -> None:
        self.prefill += prefill
        self.sample += sample
        self.calls += 1

    def close(self) -> None:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": self.job,
               "model": MODELS[self.short][0], "calls": self.calls, "prefill_tokens": self.prefill,
               "sample_tokens": self.sample, "usd": round(self.usd(), 4)}  # fmt: skip
        with LEDGER.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[{self.job}] {self.calls} calls, {self.prefill} prefill + {self.sample} sampled tokens, "
              f"${self.usd():.3f}; total paid Tinker ${spent():.3f}", flush=True)  # fmt: skip


def renderer(short: str):
    _, tok, name, _, _ = MODELS[short]
    return renderers.get_renderer(name, get_tokenizer(tok), model_name=tok)


async def client(short: str):
    return await tinker.ServiceClient().create_sampling_client_async(base_model=MODELS[short][0])


# ---------------------------------------------------------------------------------------------- baseline writer
async def cmd_write(kind: str) -> None:
    b = briefs(kind)
    rows = sorted(
        [s for s in scripts() if s["split"] == "test" and s["id"] in b],
        key=lambda s: s["id"],
    )
    R = renderer(WRITER)
    stop = R.get_stop_sequences()
    sc = await client(WRITER)
    meter, sem = Meter(f"write-{WRITER}-{kind}", WRITER), asyncio.Semaphore(PAR)
    params = tinker.SamplingParams(max_tokens=DRAFT["max_tokens"], temperature=DRAFT["temp"], stop=stop)

    async def one(s):
        async with sem:
            meter.check()
            prompt = R.build_generation_prompt(
                [
                    {"role": "system", "content": WRITER_SYSTEM},
                    {"role": "user", "content": f"Brief: {b[s['id']]}"},
                ]
            )
            # unseeded: a seed with num_samples > 1 returns identical samples
            resp = await retry(lambda: sc.sample_async(prompt=prompt, num_samples=DRAFT["n"], sampling_params=params))
            out = []
            for k, seq in enumerate(resp.sequences):
                msg, ok = R.parse_response(seq.tokens)
                text = renderers.get_text_content(msg).strip() if ok else ""
                out.append(
                    {
                        "id": s["id"],
                        "k": k,
                        "text": text,
                        "finished": bool(ok),
                        "n_tokens": len(seq.tokens),
                    }
                )
            meter.add(prompt.length, sum(len(q.tokens) for q in resp.sequences))
            return out

    t0 = time.time()
    drafts = [d for outs in await asyncio.gather(*[one(s) for s in rows]) for d in outs]
    meter.close()
    write_jsonl(DATA / "drafts" / f"{WRITER}_{kind}.jsonl", drafts)
    print(f"{WRITER}/{kind}: {len(drafts)} drafts in {time.time() - t0:.0f}s; "
          f"finished {sum(d['finished'] for d in drafts)}")  # fmt: skip


# ---------------------------------------------------------------------------------------------- panel
def swap(p: dict) -> dict:
    return {k.replace("_a", "_X").replace("_b", "_a").replace("_X", "_b"): v for k, v in p.items()}


async def p_side_a(short: str, pairs: list[dict], target: str, job: str) -> list[float]:
    """Per pair, P(side A wins), averaged over the asked order and the swapped order."""
    dr = DecisionRenderer(renderer(short))
    sc = await client(short)
    meter, sem = Meter(job, short), asyncio.Semaphore(PAR)
    ch = pair_choices(target)

    async def ask(p) -> dict:
        async with sem:
            meter.check()
            rendering = dr.render(Decision(judge_text(p, target), ch))
            res = await retry(lambda: sample_decision(sc, rendering))
            meter.add(len(rendering.tokens), 1)
            return res

    async def one(p) -> float:
        first, second = await asyncio.gather(ask(p), ask(swap(p)))
        return (first["A"] + second["B"]) / 2

    out = list(await asyncio.gather(*[one(p) for p in pairs]))
    meter.close()
    return out


async def cmd_known() -> None:
    out = {}
    for name, target in (("views", "views"), ("likes", "likes")):
        pairs = read_jsonl(DATA / "pairs" / f"{name}_test.jsonl")
        if not pairs:
            continue
        for short in PANEL:
            pa = await p_side_a(short, pairs, target, f"known-{short}-{name}")
            rows = [{"pair": i, "brand": p["brand_a"], "brand_b": p["brand_b"],
                     "p_right": x if p["winner"] == "A" else 1 - x}
                    for i, (p, x) in enumerate(zip(pairs, pa, strict=True))]  # fmt: skip
            out[f"{name}|{short}"] = rows
            acc = sum(r["p_right"] > 0.5 for r in rows) / len(rows)
            print(name, short, f"acc {acc:.3f} n={len(rows)}", flush=True)
    (RESULTS / "judges").mkdir(parents=True, exist_ok=True)
    (RESULTS / "judges" / "panel_test_probs.json").write_text(json.dumps(out) + "\n")


async def cmd_grade() -> None:
    """For every scored arm: the selected (best-of-8), the first and the length-matched draft against the real script,
    both orders. Incremental: a draft (arm, brief, k) already graded by a judge is not sent again."""
    real = {s["id"]: s for s in scripts()}
    real_words = real_word_counts()
    path = DATA / "panel" / "grades.jsonl"
    old = read_jsonl(path) if path.exists() else []
    sels = {}
    for f in sorted((DATA / "scored").glob("*.jsonl")):
        sels[f.stem] = select(read_jsonl(f), draft_words(f.stem), real_words)
    graded = {}
    for r in old:  # pilot rows have no k: it is the pick they were graded for
        k = r.get("k", sels.get(r["arm_kind"], {}).get(r["id"], {}).get(r["which"]))
        if k is not None:
            graded[(r["arm_kind"], r["id"], k, r["judge"])] = r["p"]
    texts = {ak: {(d["id"], d["k"]): d["text"] for d in read_jsonl(DATA / "drafts" / f"{ak}.jsonl")} for ak in sels}
    for short in PANEL:
        todo = sorted({(ak, rid, sel[w]) for ak, ss in sels.items() for rid, sel in ss.items() for w in WHICH
                       if (ak, rid, sel[w], short) not in graded})  # fmt: skip
        print(f"{short}: {len(todo)} new drafts to grade, both orders", flush=True)
        if not todo:
            continue
        pairs = []
        for ak, rid, k in todo:
            sr = real[rid]
            pairs.append({"brand_a": sr["brand"], "title_a": "", "script_a": texts[ak][(rid, k)] or "(no answer)",
                          "brand_b": sr["brand"], "title_b": "", "script_b": sr["script"]})  # fmt: skip
        pa = await p_side_a(short, pairs, "views", f"grade-{short}")
        for (ak, rid, k), x in zip(todo, pa, strict=True):
            graded[(ak, rid, k, short)] = x
    rows = [{"arm_kind": ak, "id": rid, "which": w, "k": sel[w], "judge": short, "p": graded[(ak, rid, sel[w], short)]}
            for ak, ss in sels.items() for rid, sel in ss.items() for w in WHICH for short in PANEL]  # fmt: skip
    write_jsonl(path, rows)
    print(f"saved {len(rows)} panel grades")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["write", "known", "grade"])
    ap.add_argument("--kind", default="theirs", choices=["theirs", "ours"])
    a = ap.parse_args()
    coro = {"write": lambda: cmd_write(a.kind), "known": cmd_known, "grade": cmd_grade}[a.cmd]()
    asyncio.run(coro)


if __name__ == "__main__":
    main()
