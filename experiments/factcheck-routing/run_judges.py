"""
Closed-book AI judges on the 240 fact-check statements (Modal vLLM, one H100 per model, in parallel).

    modal run run_judges.py            # all models
    modal run run_judges.py --smoke    # 6 items, 2 models

Per model and statement:
    p_true    P(True) / (P(True) + P(False)) from the answer token's top-20 logprobs, every spelling summed
    samples   8 unseeded answers at T = 0.7 (self-consistency)
    p3        P(False), P(Mixed), P(True) for the three-way secondary, same logprob method
Qwen3 runs with thinking off, so the answer is the first token. gpt-oss-20b reasons first (effort low); its greedy
reasoning is then fed back with the final-channel header and the next token's logprobs are read.

Each model's output is cached in ~/.cache/steerlab/factcheck-routing/judge_<model>.json; a rerun skips cached models.
The worker data never leave the laptop: only statement, speaker, party, context and year are sent.
"""

import json
import time
from pathlib import Path

import modal

CACHE = Path.home() / ".cache/steerlab/factcheck-routing"
MODELS = ["Qwen/Qwen3-8B", "Qwen/Qwen3-32B", "openai/gpt-oss-20b"]
N_SAMPLES, TEMP = 8, 0.7
H100_PER_HOUR = 3.95

PROMPT2 = (
    "Is the following claim accurate? Use only what you already know.\n\n{card}\n\n"
    "Answer True if the claim is accurate or mostly accurate. Answer False if it is mostly false, false, "
    "or wildly false. Reply with one word: True or False."
)
PROMPT3 = (
    "How accurate is the following claim? Use only what you already know.\n\n{card}\n\n"
    "Answer True if the claim is accurate or mostly accurate, Mixed if it is partly accurate but leaves out "
    "important details or takes things out of context, and False if it is mostly false, false, or wildly false. "
    "Reply with one word: True, Mixed or False."
)


def card(it):
    lines = [f'Claim: "{it["statement"]}"', f"Speaker: {it['speaker']}"]
    if it.get("party"):
        lines[-1] += f" ({it['party']})"
    if it.get("context") and it["context"] != "nan":
        lines.append(f"Where: {it['context']}")
    lines.append(f"When: {it.get('date') or it['year']}")
    lines.append(f"Country: {it['country']}")
    return "\n".join(lines)


app = modal.App("factcheck-routing")
volume = modal.Volume.from_name("factcheck-routing", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.11.0", "transformers==4.57.1", "huggingface_hub==0.35.3")
    .env({"HF_HOME": "/vol/hf"})
)


@app.function(image=image, gpu="H100", timeout=40 * 60, volumes={"/vol": volume})
def judge(model, cards):
    import math

    from vllm import LLM, SamplingParams

    t0 = time.time()
    is_oss = "gpt-oss" in model
    llm = LLM(model=model, max_model_len=4096, gpu_memory_utilization=0.9)
    tok = llm.get_tokenizer()
    load_s = time.time() - t0

    def chat(user):
        msgs = [{"role": "user", "content": user}]
        if is_oss:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def probs(lp_dict, words):
        # Sum every spelling (" True", "True", "TRUE", ...). Never key a dict by the stripped token: vLLM lists the
        # most likely first, and a dict would keep the last, least likely spelling (the Stage 2 bug).
        top = [(v.decoded_token.strip().lower(), v.logprob) for v in lp_dict.values()]
        mass = [sum(math.exp(lp) for t, lp in top if t == w) for w in words]
        tot = sum(mass)
        return [m / tot for m in mass] if tot > 0 else [1 / len(words)] * len(words), tot

    def final_text(text):
        return text.split("<|channel|>final<|message|>")[-1] if is_oss else text

    def oss_prefix(prompt, out_text):
        """Greedy reasoning, then the final-channel header, so the next token is the answer."""
        reasoning = out_text.split("<|channel|>analysis<|message|>", 1)[-1].split("<|end|>", 1)[0]
        return (
            prompt
            + "<|channel|>analysis<|message|>"
            + reasoning
            + "<|end|><|start|>assistant<|channel|>final<|message|>"
        )

    def logprob_pass(template, words):
        prompts = [chat(template.format(card=c)) for c in cards]
        reasoning = [None] * len(prompts)
        if is_oss:
            sp = SamplingParams(
                temperature=0.0,
                max_tokens=1500,
                skip_special_tokens=False,
                stop=["<|end|>"],
                include_stop_str_in_output=True,
            )
            outs = llm.generate(prompts, sp)
            reasoning = [o.outputs[0].text for o in outs]
            prompts = [oss_prefix(p, r) for p, r in zip(prompts, reasoning)]
        sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20, repetition_penalty=1.0)
        outs = llm.generate(prompts, sp)
        res = []
        for o, r in zip(outs, reasoning):
            p, mass = probs(o.outputs[0].logprobs[0], words)
            res.append({"p": p, "mass": mass, "token": o.outputs[0].text, "reasoning": r})
        return res

    t1 = time.time()
    two = logprob_pass(PROMPT2, ["true", "false"])
    three = logprob_pass(PROMPT3, ["false", "mixed", "true"])
    sp = SamplingParams(
        n=N_SAMPLES,
        temperature=TEMP,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        max_tokens=1500 if is_oss else 4,
        skip_special_tokens=False,
    )
    outs = llm.generate([chat(PROMPT2.format(card=c)) for c in cards], sp)
    samples = [[final_text(x.text) for x in o.outputs] for o in outs]
    return {"model": model, "load_s": load_s, "gen_s": time.time() - t1, "two": two, "three": three, "samples": samples}


@app.local_entrypoint()
def main(smoke: bool = False):
    CACHE.mkdir(parents=True, exist_ok=True)
    items = [json.loads(line) for line in (CACHE / "items.jsonl").read_text().splitlines()]
    cards = [card(it) for it in items]
    if smoke:
        # Smoke 2 (prompt check) uses only half-true / in-between statements: they are not in the binary analysis.
        sel = [i for i, it in enumerate(items) if it["truth"] is None]
        for m in ["Qwen/Qwen3-8B"]:
            out = judge.remote(m, [cards[i] for i in sel])
            out["ids"] = [items[i]["id"] for i in sel]
            (CACHE / f"smoke_{m.split('/')[1]}.json").write_text(json.dumps(out, indent=1))
            print(m, "load", round(out["load_s"]), "s gen", round(out["gen_s"]), "s")
            pt = [t["p"][0] for t in out["two"]]
            print("mean P(True)", sum(pt) / len(pt), "share > 0.5", sum(x > 0.5 for x in pt) / len(pt))
            for i, t, th, s in zip(sel, out["two"], out["three"], out["samples"]):
                print(
                    items[i]["gt_label"],
                    [round(x, 3) for x in t["p"]],
                    round(t["mass"], 3),
                    repr(t["token"]),
                    [round(x, 2) for x in th["p"]],
                    [x.strip()[:8] for x in s],
                )
        return
    todo = [m for m in MODELS if not (CACHE / f"judge_{m.split('/')[1]}.json").exists()]
    t0 = time.time()
    calls = {m: judge.spawn(m, cards) for m in todo}
    (CACHE / "calls.json").write_text(json.dumps({m: c.object_id for m, c in calls.items()}))
    for m, c in calls.items():
        out = c.get()
        out["ids"] = [it["id"] for it in items]
        out["wall_s_since_launch"] = time.time() - t0
        (CACHE / f"judge_{m.split('/')[1]}.json").write_text(json.dumps(out))
        print(f"{m}: load {out['load_s']:.0f}s gen {out['gen_s']:.0f}s, wall {out['wall_s_since_launch']:.0f}s")
