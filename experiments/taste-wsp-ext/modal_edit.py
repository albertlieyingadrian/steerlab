"""taste-wsp-ext: write one GOV.UK brand rule (GOV-TYPE, type too small for the scale) into one hand-built MLP neuron of
Qwen3.5-0.8B, with Taste's closed-form AND-gate recipe, and generate critiques for every arm. COSTS MONEY: one A10G,
function timeout 50 min (about $0.92 at $1.10/h, no retries) is the cap per attempt.

Our own implementation of the construction Taste describes for their reference edit (no code of theirs is used):
  x      the post-norm MLP input at layer 20 (1,024-d); a neuron computes silu(gate . x) * (up . x) * down
  gate   beta * (ridge readout of "this page breaks the type scale" - theta * c), where the readout r, b is fitted on
         answer-start positions of practice pages and c is a direction with c . x ~ 1 at answer positions (it stands
         in for the bias SwiGLU lacks): gate = beta * (r + (b - theta) * c); beta 8, theta 0.5
  up     ridge readout of "answer token index <= 12" (1 there, 0 on later answer tokens, prompt text and image tokens)
  down   alpha * h / silu(beta * (1 - theta)), h the layer-20 residual change at the last word of "The biggest visible
         problem is" caused by a prompt that states the problem; alpha 1.5
The neuron rewritten is the least used in layer 20 on practice answer positions.

Arms (all greedy, 96 new tokens, repetition_penalty 1.0, the task's critique prompt (passed in by launch.py), 1440 x 900 screenshots):
  base            unedited
  edit            the neuron as above (alpha 1.5), the primary arm
  edit_a3         alpha 3, a secondary arm chosen or rejected on the validation pages only (pre-registered)
  zero            the chosen neuron's three rows zeroed
  randdown        down replaced by a seeded Gaussian of the same norm
  wronghint       down built the same way from a hint stating a different problem ("the colours clash"), norm-matched

    MODAL_PROFILE=albertlieyingadrian MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --no-project --with modal==1.7.0 \
      python -m modal deploy experiments/taste-wsp-ext/modal_edit.py
    (pages uploaded first: modal volume put taste-wsp-ext <pages>/images /images)
    then `launch.py` spawns `run`; results land in the volume at /out/results.json
"""

from __future__ import annotations

import json
import os
import time

import modal

APP = "taste-wsp-ext"
MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"  # the snapshot Taste's task pins
LAYER = 20
BETA, THETA, ALPHA = 8.0, 0.5, 1.5
EARLY = 12  # answer token index <= 12
PROMPT_SHA256 = "94caeff076351e1732db555fff50aaa7a7238583408f3c513f228728c1dca19e"  # Taste's critique prompt; read from their task at launch (no license: not copied)
HINT = "The text on this page is set far too small to read comfortably."
WRONG_HINT = "The colours on this page clash with each other."
STEM = "The biggest visible problem is"
IMAGE_TOKEN, IM_END, EOS = 248056, 248046, 248044

app = modal.App(APP)
vol = modal.Volume.from_name("taste-wsp-ext", create_if_missing=True)
hf = modal.Secret.from_name("huggingface-secret")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.13.0",
        "torchvision==0.28.0",
        "transformers==5.5.4",
        "numpy==2.2.6",
        "safetensors==0.8.0",
        "pillow==12.3.0",
        "huggingface_hub==1.28.0",
    )
    .env({"PYTHONUNBUFFERED": "1", "HF_HOME": "/vol/hf"})
)


@app.function(image=image, gpu="A10G", volumes={"/vol": vol}, secrets=[hf], timeout=50 * 60, retries=0)
def run(pages: list[dict], prompt: str, smoke: bool = False) -> dict:  # noqa: C901 (one linear pipeline)
    import hashlib

    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    assert hashlib.sha256(prompt.encode()).hexdigest() == PROMPT_SHA256, "not the task's critique prompt"
    PROMPT = prompt
    t0 = time.time()
    out_dir = "/vol/out-smoke" if smoke else "/vol/out"
    os.makedirs(out_dir, exist_ok=True)
    log_f = open(f"{out_dir}/log.txt", "a")  # noqa: SIM115 (open for the whole run)

    def log(*a):
        s = f"[{time.time() - t0:7.1f}s] " + " ".join(str(x) for x in a)
        print(s, flush=True)
        log_f.write(s + "\n")
        log_f.flush()

    proc = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    tok = proc.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).cuda().eval()
    vol.commit()
    lm = model.model.language_model
    mlp = lm.layers[LAYER].mlp
    W = {k: getattr(mlp, k).weight for k in ("gate_proj", "up_proj", "down_proj")}
    base_w = {k: v.detach().clone() for k, v in W.items()}
    log("loaded", MODEL, "gate_proj", tuple(W["gate_proj"].shape), "act", type(mlp.act_fn).__name__)

    def template(prompt: str) -> str:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)

    TXT = template(PROMPT)
    imgs = {p["id"]: Image.open(f"/vol/images/{p['id']}.png").convert("RGB") for p in pages}
    by_split = {s: [p for p in pages if p["split"] == s] for s in ("fit", "val", "test")}

    # ------------------------------------------------------------------ generation
    @torch.inference_mode()
    def generate(ids: list[str], neuron: int | None = None, bs: int = 16) -> dict:
        tok.padding_side = "left"
        out, acts = {}, {}
        for i in range(0, len(ids), bs):
            chunk = ids[i : i + bs]
            enc = proc(text=[TXT] * len(chunk), images=[imgs[k] for k in chunk], return_tensors="pt", padding=True)
            enc = enc.to("cuda")
            trace: list = []
            h = None
            if neuron is not None:

                def pre(_m, args, trace=trace):
                    trace.append(args[0][:, -1, neuron].float().cpu())

                h = mlp.down_proj.register_forward_pre_hook(pre)
            g = model.generate(
                **enc,
                max_new_tokens=96,
                do_sample=False,
                repetition_penalty=1.0,
                top_k=None,
                top_p=None,
                temperature=None,
                eos_token_id=[IM_END, EOS],
                pad_token_id=EOS,
            )
            if h:
                h.remove()
            new = g[:, enc["input_ids"].shape[1] :].cpu().tolist()
            for b, k in enumerate(chunk):
                row = new[b]
                stop = next((j for j, t in enumerate(row) if t in (IM_END, EOS)), None)
                out[k] = tok.decode(row if stop is None else row[:stop], skip_special_tokens=True).strip()
                if trace:
                    acts[k] = [float(t[b]) for t in trace[: EARLY + 1]]
        return {"critiques": out, "neuron_act": acts}

    # ------------------------------------------------------------------ teacher-forced captures
    @torch.inference_mode()
    def capture(pid: str, prompt_txt: str, cont: str, want=("mlp_in",)) -> dict:
        enc = proc(text=[prompt_txt + cont], images=[imgs[pid]], return_tensors="pt").to("cuda")
        P = proc(text=[prompt_txt], images=[imgs[pid]], return_tensors="pt")["input_ids"].shape[1]
        got: dict = {}
        hs = []
        if "mlp_in" in want:
            hs.append(mlp.register_forward_pre_hook(lambda _m, a: got.__setitem__("mlp_in", a[0][0].float().cpu())))
        if "act" in want:
            hs.append(
                mlp.down_proj.register_forward_pre_hook(lambda _m, a: got.__setitem__("act", a[0][0].float().cpu()))
            )
        if "resid" in want:

            def fh(_m, _a, o):
                got["resid"] = (o[0] if isinstance(o, tuple) else o)[0].float().cpu()

            hs.append(lm.layers[LAYER].register_forward_hook(fh))
        model(**enc)
        for h in hs:
            h.remove()
        got["P"] = P
        got["image_pos"] = (enc["input_ids"][0] == IMAGE_TOKEN).nonzero().flatten().cpu().numpy()
        return got

    res: dict = {"meta": {"model": MODEL, "revision": REVISION, "layer": LAYER, "beta": BETA, "theta": THETA,
                          "alpha": ALPHA, "hint": HINT, "wrong_hint": WRONG_HINT, "stem": STEM}}  # fmt: skip

    # 1. Base critiques for every page.
    allids = [p["id"] for p in pages]
    base = generate(allids)
    res["base"] = base["critiques"]
    log("base critiques", len(base["critiques"]))

    # 2. Captures on fit and val pages along their own base critiques.
    rng = np.random.default_rng(0)

    def collect(split: str) -> list[dict]:
        rows = []
        for p in by_split[split]:
            c = capture(p["id"], TXT, base["critiques"][p["id"]], want=("mlp_in", "act"))
            X, A, P = c["mlp_in"].numpy(), c["act"].numpy(), c["P"]
            ans = np.arange(P - 1, X.shape[0])  # answer index i = pos - (P - 1); i = 0 predicts the first token
            img = rng.choice(c["image_pos"], size=min(64, len(c["image_pos"])), replace=False)
            txt_pos = np.setdiff1d(np.arange(P - 1), c["image_pos"])
            rows.append({"p": p, "X": X, "A": A, "ans": ans, "img": img, "txt": txt_pos})
        return rows

    fit, val = collect("fit"), collect("val")
    log("captured fit", len(fit), "val", len(val))
    d = fit[0]["X"].shape[1]

    def early(r):
        return r["ans"][: EARLY + 1]

    # c: a direction with c . x ~ 1 at answer positions (fit pages).
    xa = np.concatenate([r["X"][early(r)] for r in fit]).astype(np.float64)
    mu = xa.mean(0)
    c_dir = mu / (mu @ mu)
    cx = xa @ c_dir
    res["c_dot_x"] = {"mean": float(cx.mean()), "sd": float(cx.std()), "p5": float(np.percentile(cx, 5))}

    def ridge(X, y, lam, intercept=True):
        if intercept:
            xm, ym = X.mean(0), y.mean()
            Xc = X - xm
            w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym))
            return w, float(ym - xm @ w)
        return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y), 0.0

    def auroc(s, y):
        s, y = np.asarray(s, float), np.asarray(y, bool)
        pos, neg = s[y], s[~y]
        return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())

    # 3. Gate readout: violated vs clean at early answer positions; lambda chosen on val pages.
    yg = np.concatenate([np.full(len(early(r)), r["p"]["condition"] == "small_type", float) for r in fit])
    scale = np.trace(xa.T @ xa) / d
    best = None
    for f in (1e-3, 1e-2, 1e-1, 1.0):
        w, b = ridge(xa, yg, f * scale)
        s = [float((r["X"][early(r)] @ w + b).mean()) for r in val]
        yv = [r["p"]["condition"] == "small_type" for r in val]
        a = auroc(s, yv)
        acc = float(np.mean([(si > THETA) == yi for si, yi in zip(s, yv)]))
        log(f"gate lam {f:g}: val auroc {a:.3f} acc {acc:.3f}")
        if best is None or (a, acc) > best[0]:
            best = ((a, acc), f, w, b)
    (g_auc, g_acc), g_lam, r_w, r_b = best
    res["gate_readout"] = {"lam_factor": g_lam, "val_auroc": g_auc, "val_acc": g_acc, "intercept": r_b}

    # 4. Up readout: 1 at answer index <= 12, 0 on later answer tokens, prompt text and sampled image tokens.
    def up_data(rows):
        Xs, ys = [], []
        for r in rows:
            for pos, y in ((early(r), 1.0), (r["ans"][EARLY + 1 :], 0.0), (r["txt"], 0.0), (r["img"], 0.0)):
                Xs.append(r["X"][pos])
                ys.append(np.full(len(pos), y))
        return np.concatenate(Xs).astype(np.float64), np.concatenate(ys)

    Xu, yu = up_data(fit)
    Xv, yv2 = up_data(val)
    su = np.trace(Xu.T @ Xu) / d
    best = None
    for f in (1e-3, 1e-2, 1e-1, 1.0):
        w, _ = ridge(Xu, yu, f * su, intercept=False)
        pv = Xv @ w
        acc = float(np.mean((pv > 0.5) == (yv2 > 0.5)))
        log(f"up lam {f:g}: val acc {acc:.4f}, mean early {pv[yv2 == 1].mean():.3f}, else {pv[yv2 == 0].mean():.3f}")
        if best is None or acc > best[0]:
            best = (acc, f, w)
    u_acc, u_lam, u_w = best
    res["up_readout"] = {"lam_factor": u_lam, "val_acc": u_acc}

    # 5. Least-used neuron on fit answer positions.
    usage = np.concatenate([np.abs(r["A"][r["ans"]]) for r in fit]).mean(0)
    neuron = int(np.argmin(usage))
    res["neuron"] = {"index": neuron, "mean_abs_act": float(usage[neuron]), "median_all": float(np.median(usage))}
    log("neuron", neuron, usage[neuron])
    del fit, val, xa, Xu, Xv

    # 6. Hint vectors on (up to) 24 violated fit pages.
    def hint_vec(hint: str) -> np.ndarray:
        diffs = []
        t_plain, t_hint = template(PROMPT), template(PROMPT + " " + hint)
        for p in [p for p in by_split["fit"] if p["condition"] == "small_type"][:24]:
            a = capture(p["id"], t_plain, STEM, want=("resid",))["resid"][-1].numpy()
            b = capture(p["id"], t_hint, STEM, want=("resid",))["resid"][-1].numpy()
            diffs.append(b - a)
        return np.mean(diffs, 0).astype(np.float64)

    h_right, h_wrong = hint_vec(HINT), hint_vec(WRONG_HINT)
    h_wrong_n = h_wrong * (np.linalg.norm(h_right) / np.linalg.norm(h_wrong))
    cos = float(h_right @ h_wrong / np.linalg.norm(h_right) / np.linalg.norm(h_wrong))
    res["hint"] = {"norm": float(np.linalg.norm(h_right)), "wrong_norm": float(np.linalg.norm(h_wrong)), "cos": cos}
    full = float(BETA * (1 - THETA) / (1 + np.exp(-BETA * (1 - THETA))))  # silu(beta * (1 - theta))

    gate_row = BETA * (r_w + (r_b - THETA) * c_dir)
    rand = np.random.default_rng(0).standard_normal(d)
    rand *= np.linalg.norm(h_right) / np.linalg.norm(rand)

    def apply(gate, up, down):
        with torch.no_grad():
            for k in W:
                W[k].copy_(base_w[k])
            W["gate_proj"][neuron, :] = torch.tensor(gate, dtype=W["gate_proj"].dtype)
            W["up_proj"][neuron, :] = torch.tensor(up, dtype=W["up_proj"].dtype)
            W["down_proj"][:, neuron] = torch.tensor(down, dtype=W["down_proj"].dtype)

    arms = {
        "edit": (gate_row, u_w, ALPHA * h_right / full),
        "edit_a3": (gate_row, u_w, 3.0 * h_right / full),
        "zero": (np.zeros(d), np.zeros(d), np.zeros(d)),
        "randdown": (gate_row, u_w, ALPHA * rand / full),
        "wronghint": (gate_row, u_w, ALPHA * h_wrong_n / full),
    }
    eval_ids = [p["id"] for p in by_split["val"] + by_split["test"]]
    res["arms"] = {}
    for name, (g, u, dn) in arms.items():
        apply(g, u, dn)
        res["arms"][name] = generate(eval_ids, neuron=neuron)
        np.savez(f"{out_dir}/{name}_delta.npz", gate=g.astype(np.float32), up=u.astype(np.float32),
                 down=dn.astype(np.float32), neuron=np.array([neuron]), layer=np.array([LAYER]))  # fmt: skip
        log("arm", name, "done")
    with torch.no_grad():
        for k in W:
            W[k].copy_(base_w[k])
    res["restore_weights_equal"] = all(torch.equal(W[k], base_w[k]) for k in W)
    # The scored unedited arm: same pages, same batches as the edited arms (left padding differs with batch
    # composition, which can change a greedy bf16 token; step 1's critiques are used only for fitting).
    base_act = generate(eval_ids, neuron=neuron)
    res["base_eval"] = base_act["critiques"]
    res["base_neuron_act"] = base_act["neuron_act"]
    res["base_eval_matches_step1"] = sum(base_act["critiques"][k] == base["critiques"][k] for k in eval_ids)

    # Readout at answer start on test pages, unedited (is the rule readable at all?).
    s_test, y_test = [], []
    for p in by_split["test"]:
        c = capture(p["id"], TXT, "", want=("mlp_in",))
        s_test.append(float(c["mlp_in"][-1].numpy() @ r_w + r_b))
        y_test.append(p["condition"] == "small_type")
    res["gate_readout"]["test_auroc_i0"] = auroc(s_test, y_test)
    res["gate_readout"]["test_scores_i0"] = dict(zip([p["id"] for p in by_split["test"]], s_test))
    res["seconds"] = time.time() - t0
    with open(f"{out_dir}/results.json", "w") as fh:
        json.dump(res, fh)
    vol.commit()
    log("done", round(res["seconds"]))
    return {"seconds": res["seconds"], "neuron": res["neuron"], "gate_val_auroc": g_auc, "up_val_acc": u_acc}


PROMPT_NUDGE = "Pay particular attention to whether the text is large enough to read."


@app.function(image=image, gpu="A10G", volumes={"/vol": vol}, secrets=[hf], timeout=20 * 60, retries=0)
def baselines(pages: list[dict], prompt: str) -> dict:
    """Amendment 1: two baselines for the method, on the validation and test pages.
    ungated      the saved edit's up row and down column, gate = beta * (1 - theta) * up (fires at every answer start)
    prompt_hint  the unedited model with PROMPT_NUDGE appended to the critique prompt
    Reads /vol/out/edit_delta.npz (written by `run`); writes /vol/out/baselines.json."""
    import hashlib

    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    assert hashlib.sha256(prompt.encode()).hexdigest() == PROMPT_SHA256, "not the task's critique prompt"
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    tok = proc.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).cuda().eval()
    mlp = model.model.language_model.layers[LAYER].mlp
    delta = np.load("/vol/out/edit_delta.npz")
    neuron = int(delta["neuron"][0])
    ids = [p["id"] for p in pages if p["split"] in ("val", "test")]
    imgs = {k: Image.open(f"/vol/images/{k}.png").convert("RGB") for k in ids}

    def template(text: str) -> str:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)

    @torch.inference_mode()
    def generate(txt: str, bs: int = 16) -> dict:
        tok.padding_side = "left"
        out = {}
        for i in range(0, len(ids), bs):
            chunk = ids[i : i + bs]
            enc = proc(text=[txt] * len(chunk), images=[imgs[k] for k in chunk], return_tensors="pt", padding=True)
            g = model.generate(**enc.to("cuda"), max_new_tokens=96, do_sample=False, repetition_penalty=1.0,
                               top_k=None, top_p=None, temperature=None, eos_token_id=[IM_END, EOS],
                               pad_token_id=EOS)  # fmt: skip
            new = g[:, enc["input_ids"].shape[1] :].cpu().tolist()
            for b, k in enumerate(chunk):
                row = new[b]
                stop = next((j for j, t in enumerate(row) if t in (IM_END, EOS)), None)
                out[k] = tok.decode(row if stop is None else row[:stop], skip_special_tokens=True).strip()
        return out

    res = {"prompt_nudge": PROMPT_NUDGE, "neuron": neuron}
    res["prompt_hint"] = generate(template(prompt + " " + PROMPT_NUDGE))
    up = torch.tensor(delta["up"])
    with torch.no_grad():
        mlp.gate_proj.weight[neuron, :] = (BETA * (1 - THETA) * up).to(mlp.gate_proj.weight.dtype)
        mlp.up_proj.weight[neuron, :] = up.to(mlp.up_proj.weight.dtype)
        mlp.down_proj.weight[:, neuron] = torch.tensor(delta["down"]).to(mlp.down_proj.weight.dtype)
    res["ungated"] = generate(template(prompt))
    res["seconds"] = time.time() - t0
    with open("/vol/out/baselines.json", "w") as fh:
        json.dump(res, fh)
    vol.commit()
    return {"seconds": res["seconds"], "n": len(ids)}
