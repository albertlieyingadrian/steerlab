"""Distill between literal and letter answers on the same question during RL."""

import json
import re
import sys

import modal

from lookup import ROOT, questions
from pilot import MODEL, START, image, volume

app = modal.App("value-format-dec29")
SEEDS = (127, 139, 151)


def unpack(question, omit):
    q, menu = question.split(" A = ", 1)
    options = re.findall(r"[ABC] = ([^.]+)", "A = " + menu)
    assert len(options) == 3
    if omit:
        match = re.fullmatch(
            r"Two instrument readings: (sensor-\d+) reports (\w+); (sensor-\d+) reports (\w+)\. What moisture state does (sensor-\d+) report\?",
            q,
        )
        a, x, b, y, target = match.groups()
        assert (x == "unspecified") != (y == "unspecified")
        name, value = (b, y) if x == "unspecified" else (a, x)
        q = f"The available log says {name} reports {value}. What moisture state does {target} report?"
    literal = [s if s != "insufficient information" else "unknown" for s in options]
    return q + " A = " + menu, q + " Answer in one word.", literal


@app.function(
    image=image.add_local_python_source("pilot", "lookup"),
    gpu="H100",
    cpu=2,
    memory=16384,
    volumes={"/vol": volume},
    timeout=1800,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def run(seed: int):
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert seed in SEEDS
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model = PeftModel.from_pretrained(base, START, is_trainable=True).eval()
    params = [p for p in model.parameters() if p.requires_grad]
    initial = [p.detach().clone() for p in params]
    abc = [tok.encode(s, add_special_tokens=False) for s in "ABC"]
    assert all(len(ids) == 1 for ids in abc)

    def chat(q):
        return tok.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def pack(rows, omit=False):
        batches = []
        for i in range(0, len(rows), 8):
            letter, word, answer_ids, gold, defer = [], [], [], [], []
            for q, g, d in rows[i : i + 8]:
                a, b, options = unpack(q, omit)
                letter.append(chat(a))
                prompt = chat(b)
                for s in options:
                    ans = tok.encode(s, add_special_tokens=False)
                    answer_ids.append(ans)
                    word.append(prompt + ans)
                gold.append(g)
                defer.append(d)

            def pad(inputs):
                return tok.pad({"input_ids": inputs}, padding=True, return_tensors="pt").to("cuda")

            batches.append(
                (
                    pad(letter),
                    pad(word),
                    answer_ids,
                    torch.tensor(gold, device="cuda"),
                    torch.tensor(defer, device="cuda"),
                )
            )
        return batches

    def last(x, k):
        pos = (x.attention_mask.cumsum(-1) - 1).clamp_min(0)
        return model(**x, position_ids=pos, logits_to_keep=k, use_cache=False).logits.float()

    def zletter(x):
        return last(x, 1)[:, -1, [ids[0] for ids in abc]]

    def zword(x, answers):
        n = max(map(len, answers))
        logp = last(x, n + 1).log_softmax(-1)
        values = [
            logp[i, -len(ans) - 1 : -1].gather(1, torch.tensor(ans, device="cuda")[:, None]).sum()
            for i, ans in enumerate(answers)
        ]
        return torch.stack(values).reshape(-1, 3)

    @torch.no_grad()
    def scores(data):
        result = {"letter": [], "literal": []}
        for x, y, ans, g, d in data:
            for mode, z in (("letter", zletter(x)), ("literal", zword(y, ans))):
                p = z.softmax(1)
                pr = p.gather(1, d[:, None]).flatten()
                ok = p[::2].gather(1, g[::2, None]).flatten()
                result[mode].extend(torch.stack([pr[::2], pr[1::2], ok], 1).tolist())
        return result

    train = pack(questions(seed, 384, seed * 10000, "train"))
    rows = questions(seed + 1, 48, seed * 10000 + 2000, "transfer")
    panels = {"marker": pack(rows), "omitted": pack(rows, True)}
    out = {"start": {key: scores(b) for key, b in panels.items()}}
    teachers = []
    hits = [0, 0]
    with torch.no_grad():
        for x, y, ans, g, d in train:
            z, t = zletter(x), zword(y, ans)
            correct = g.clone()
            correct[1::2] = d[1::2]
            for j, v in enumerate((z, t)):
                hits[j] += int((v.argmax(1) == correct).sum())
            teachers.append((z, t))
    out["teacher_accuracy"] = [i / (2 * 384) for i in hits]
    for arm in ("plain", "letter_kl", "literal_kl", "labels"):
        with torch.no_grad():
            for p, p0 in zip(params, initial, strict=True):
                p.copy_(p0)
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=0)
        out[arm] = {}
        for step, ((x, _, _, g, d), (z0, t)) in enumerate(zip(train, teachers, strict=True), 1):
            opt.zero_grad(set_to_none=True)
            z = zletter(x)
            acts = torch.multinomial(z.detach().softmax(1), 16, replacement=True)
            r = acts.eq(g[:, None]).float()
            lp = z.log_softmax(1)
            loss = -((r - r.mean(1, keepdim=True)) * lp.gather(1, acts)).mean()
            if arm in ("letter_kl", "literal_kl"):
                target = z0 if arm == "letter_kl" else t
                loss += 0.3 * (lp.exp() * (lp - target.log_softmax(1))).sum(1).mean()
            if arm == "labels":
                col = d[:, None]
                odds = z.gather(1, col).flatten() - z.scatter(1, col, -torch.inf).logsumexp(1)
                loss += 0.3 * F.binary_cross_entropy_with_logits(
                    odds.reshape(-1, 2),
                    torch.tensor([0.0, 1.0], device="cuda").expand(len(d) // 2, 2),
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            if step in (24, 96):
                out[arm][str(step)] = {key: scores(b) for key, b in panels.items()}
        print(seed, arm, flush=True)
    return out


if __name__ == "__main__":
    seed = int(sys.argv[1])
    assert seed in SEEDS
    record = ROOT / f"format{seed}.call"
    if not record.exists():
        with record.open("x") as f:
            call = modal.Function.from_name("value-format-dec29", "run").spawn(seed)
            print(call.object_id, file=f)
    (ROOT / f"format{seed}.json").write_text(
        json.dumps(modal.FunctionCall.from_id(record.read_text().strip()).get()) + "\n"
    )
