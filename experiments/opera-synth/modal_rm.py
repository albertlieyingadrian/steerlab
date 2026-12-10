"""The vote-trained judge on Modal (used when Tinker's training slots were blocked for more than two hours).

Same recipe as rm_judge.py on Tinker: Inkling-2-Mini (public weights, thinkingmachines/Inkling-2-Mini), LoRA rank 32,
Adam lr 1e-4, batch 32, cross-entropy on the single answer token of the cookbook's decision rendering, the pass
chosen on the select votes by agreement with the voter's expected preference, both orders averaged at read time.
The prompts and targets are Tinker's exact tokens: they are rendered locally with the same DecisionRenderer and
shipped as token ids, so only the trainer differs: PEFT LoRA (alpha 32) on every nn.Linear of the text model
(attention, loop gates, routers' neighbours); the 128 experts are 3D weight tensors that PEFT cannot wrap, so they
stay frozen (Tinker's LoRA may cover them).

COSTS MONEY (Modal H100, workspace albertlieyingadrian only).
    T=data/venv-tinker/bin/python
    $T modal_rm.py prep  --arm real --votes rm_votes4          # -> data/<arm>/modal_rm/*.pkl.gz (local)
    MODAL_PROFILE=albertlieyingadrian ../../.venv/bin/modal run modal_rm.py::smoke --arm real
    MODAL_PROFILE=albertlieyingadrian ../../.venv/bin/modal run modal_rm.py::main --arm real --name main4m --epochs 2
Results: results/<arm>/rm_<name>.json (select and held-out agreement, like rm_judge.py) and the held-out readings.
"""

from __future__ import annotations

import gzip
import json
import pickle
import time
from pathlib import Path

import modal

app = modal.App("opera-synth-rm")
VOL = "/vol"
volume = modal.Volume.from_name("opera-synth", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.9.1",
        "transformers==5.27.0",
        "peft==0.18.0",
        "accelerate",
        "hf_transfer==0.1.9",
        "safetensors",
        "numpy",
    )
    .env(
        {
            "HF_HOME": f"{VOL}/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "USE_HUB_KERNELS": "NO",
        }
    )  # no remote kernel code: transformers' own torch fallback
)
MODEL = "thinkingmachines/Inkling-2-Mini"
CFG = {"rank": 32, "alpha": 32, "batch": 32, "lr": 1e-4}


# ---------------------------------------------------------------------------------------------------- local prep
def prep(arm: str, votes: str) -> None:
    import random

    import arm_data
    from common import DATA, read_jsonl
    from rm_judge import DECIDER, decision

    A = arm_data.load(arm)
    rows = read_jsonl(A.dir / f"{votes}.jsonl")
    out = DATA / arm / "modal_rm"
    out.mkdir(parents=True, exist_ok=True)

    def rend(q, x, y):
        r = DECIDER.render(decision(q, x, y))
        return {
            "tokens": list(r.tokens),
            "pos": r.choice_pos,
            "A": r.label_tokens["A"],
            "B": r.label_tokens["B"],
        }

    tune = [v for v in rows if v["split"] == "tune"]
    select = random.Random(2).sample([v for v in rows if v["split"] == "select"], 400)  # as rm_judge.cmd_train
    held = [v for v in rows if v["split"] == "heldout"]
    data = {"tune": [], "select": [], "heldout": []}
    for v in tune:
        q = A.question(v["qid"])
        data["tune"].append(
            {
                **rend(q, A.text(v["a"], v["qid"]), A.text(v["b"], v["qid"])),
                "target": "A" if v["vote"] else "B",
            }
        )
    for name, part in (("select", select), ("heldout", held)):
        for v in part:
            q = A.question(v["qid"])
            ta, tb = A.text(v["a"], v["qid"]), A.text(v["b"], v["qid"])
            data[name].append({"vote": v, "ab": rend(q, ta, tb), "ba": rend(q, tb, ta)})
    with gzip.open(out / f"{votes}.pkl.gz", "wb") as fh:
        pickle.dump(data, fh)
    print({k: len(v) for k, v in data.items()}, "->", out / f"{votes}.pkl.gz")


# ---------------------------------------------------------------------------------------------------- remote
@app.function(image=image, gpu="H100", volumes={VOL: volume}, timeout=24 * 3600)
def train(blob: bytes, name: str, epochs: int, limit: int | None = None, ckpt: bool = True) -> dict:
    import random

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    data = pickle.loads(gzip.decompress(blob))
    if limit:
        data = {
            "tune": data["tune"][:limit],
            "select": data["select"][: max(8, limit // 4)],
            "heldout": data["heldout"][: max(8, limit // 4)],
        }
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL,
        dtype=torch.bfloat16,
        device_map="cuda",
        experts_implementation="grouped_mm",
    )
    load_s = time.time() - t0
    linear = sorted(
        {
            n.split(".")[-1]
            for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and "lm_head" not in n and "vision" not in n and "audio" not in n
        }
    )
    print("lora targets", linear, flush=True)
    if ckpt:
        model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=CFG["rank"],
            lora_alpha=CFG["alpha"],
            target_modules=linear,
            lora_dropout=0.0,
            task_type=None,
        ),
    )
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=CFG["lr"])

    def logits_at(ex):
        ids = torch.tensor([ex["tokens"][: ex["pos"]]], device="cuda")
        return model(input_ids=ids).logits[0, -1].float()

    @torch.no_grad()
    def read(items):
        model.eval()
        ps = []
        for it in items:
            out = []
            for key, lab in (("ab", "A"), ("ba", "B")):
                r = it[key]
                lg = logits_at(r)
                pr = torch.softmax(torch.stack([lg[r["A"]], lg[r["B"]]]), 0)
                out.append(float(pr[0] if lab == "A" else pr[1]))
            ps.append(sum(out) / 2)
        model.train()
        return ps

    def agree(ps, items):
        n = len(items)
        z = list(zip(ps, [it["vote"] for it in items], strict=True))
        return {
            "n": n,
            "vote": sum((p > 0.5) == bool(v["vote"]) for p, v in z) / n,
            "voter_preference": sum((p > 0.5) == (v["p_voter"] > 0.5) for p, v in z) / n,
            "team_preference": sum((p > 0.5) == (v["p_team"] > 0.5) for p, v in z) / n,
        }

    log, best = [], None
    best_dir = f"{VOL}/rm_adapters/{name}"
    model.train()
    for epoch in range(1, epochs + 1):
        order = list(range(len(data["tune"])))
        random.Random(epoch).shuffle(order)
        losses, te = [], time.time()
        for s in range(0, len(order) - CFG["batch"] + 1, CFG["batch"]):
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for i in order[s : s + CFG["batch"]]:
                ex = data["tune"][i]
                lg = logits_at(ex)
                loss = torch.nn.functional.cross_entropy(lg[None], torch.tensor([ex[ex["target"]]], device="cuda"))
                (loss / CFG["batch"]).backward()
                tot += float(loss)
            opt.step()
            losses.append(tot / CFG["batch"])
            if len(losses) % 20 == 0 or len(losses) <= 2:
                print(
                    f"epoch {epoch} batch {len(losses)} loss {sum(losses[-20:]) / len(losses[-20:]):.3f} "
                    f"{(time.time() - te) / len(losses):.1f}s/batch",
                    flush=True,
                )
        sel = agree(read(data["select"]), data["select"])
        row = {
            "epoch": epoch,
            "train_loss": sum(losses) / max(1, len(losses)),
            "select": sel,
            "train_s": round(time.time() - te),
        }
        # Held-out read after every pass (reported for every pass; the pass is still chosen on select only), so the
        # bar can be checked before the last pass ends. Kept on the volume.
        hp = read(data["heldout"])
        inks = {"inkling_base", "inkling_base_t1a", "inkling_base_t1b"}
        diff = [i for i, it in enumerate(data["heldout"]) if not ({it["vote"]["a"], it["vote"]["b"]} <= inks)]
        row["heldout"] = agree(hp, data["heldout"])
        row["heldout_different_writers"] = agree([hp[i] for i in diff], [data["heldout"][i] for i in diff])
        Path(f"{VOL}/rm_adapters").mkdir(parents=True, exist_ok=True)
        Path(f"{VOL}/rm_adapters/{name}_e{epoch}_heldout.json").write_text(
            json.dumps([{**it["vote"], "p_judge": q} for it, q in zip(data["heldout"], hp, strict=True)])
        )
        volume.commit()
        log.append(row)
        print(json.dumps(row), flush=True)
        if best is None or sel["voter_preference"] > best["select"]["voter_preference"]:
            best = row
            model.save_pretrained(best_dir)
            volume.commit()
    if best["epoch"] != epochs:  # reload the chosen pass before the held-out read
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(model, load_file(f"{best_dir}/adapter_model.safetensors"))
    held_ps = read(data["heldout"])
    return {
        "name": name,
        "base": MODEL,
        "trainer": "modal-peft",
        "cfg": {**CFG, "epochs": epochs, "targets": linear},
        "n_tune": len(data["tune"]),
        "n_select": len(data["select"]),
        "best_epoch": best["epoch"],
        "adapter": best_dir,
        "log": log,
        "heldout": agree(held_ps, data["heldout"]),
        "heldout_ceiling_vote": sum((it["vote"]["p_voter"] > 0.5) == bool(it["vote"]["vote"]) for it in data["heldout"])
        / len(data["heldout"]),
        "heldout_probs": [{**it["vote"], "p_judge": p} for it, p in zip(data["heldout"], held_ps, strict=True)],
        "load_s": round(load_s),
        "wall_s": round(time.time() - t0),
    }


def _blob(arm: str, votes: str) -> bytes:
    from common import DATA

    return (DATA / arm / "modal_rm" / f"{votes}.pkl.gz").read_bytes()


def _save(arm: str, res: dict) -> None:
    from common import DATA, RESULTS, append_jsonl, write_jsonl

    probs = res.pop("heldout_probs")
    write_jsonl(DATA / arm / f"rm_{res['name']}_heldout_probs.jsonl", probs)
    (RESULTS / arm / f"rm_{res['name']}.json").write_text(json.dumps({"arm": arm, **res}, indent=1))
    append_jsonl(
        RESULTS / "spend_modal.jsonl",
        [
            {
                "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "stage": f"rm-{arm}-{res['name']}",
                "model": "inkling-rm",
                "method": "train",
                "items": res["n_tune"],
                "wall_s": res["wall_s"],
                "gpu_s": res["wall_s"],
                "usd_est": round(res["wall_s"] * 3.95 / 3600, 4),
            }
        ],
    )
    print(json.dumps({k: v for k, v in res.items() if k != "log"}, indent=1))


@app.local_entrypoint()
def smoke(
    arm: str = "real",
    votes: str = "rm_votes4",
    limit: int = 64,
    ckpt: bool = True,
    gpu: str = "H100",
):
    res = train.with_options(gpu=gpu).remote(_blob(arm, votes), f"smoke-{arm}", 1, limit, ckpt)
    res.pop("heldout_probs")
    print(json.dumps(res, indent=1))


@app.local_entrypoint()
def main(
    arm: str = "real",
    votes: str = "rm_votes4",
    name: str = "main4m",
    epochs: int = 2,
    ckpt: bool = True,
    gpu: str = "H100",
):
    _save(
        arm,
        train.with_options(gpu=gpu).remote(_blob(arm, votes), name, epochs, None, ckpt),
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep"])
    ap.add_argument("--arm", default="real")
    ap.add_argument("--votes", default="rm_votes4")
    a = ap.parse_args()
    prep(a.arm, a.votes)
