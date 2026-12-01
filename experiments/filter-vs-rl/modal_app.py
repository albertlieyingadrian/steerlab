"""The GPU side of Model voice Episode 11 on Modal (app `filter-vs-rl`).

    MODAL_PROFILE=albertlieyingadrian modal deploy experiments/filter-vs-rl/modal_app.py

- `Ensemble`: their released three-model human-vs-AI detector (ModernBERT-base, RoBERTa-base, DeBERTa-v3-large with a
  mean-pool head), loaded from the model repo and scored exactly as their `SuperEnsembleV5.predict_p_human`
  (max 256 tokens; p_human = 0.40 ModernBERT + 0.35 DeBERTa + 0.25 RoBERTa), without their 4-decimal rounding.
- `train_ours` / `Ours`: our own tweet detector, Qwen3-0.6B as a two-class sequence classifier, full fine-tune on their
  2,526 training rows; the epoch is chosen on a by-author validation split of those rows (never their eval set).
- `Writer`: Qwen3-32B (thinking off) for the few-shot arms, plain sampling or deslop's backtracking sampler, both at
  T 0.72, top-p 0.8, top-k 20 (the sampler's defaults), 240 new tokens.

The other judges are the lab's deployed apps: `deslop.Detectors` (Binoculars, Fast-DetectGPT, Desklib),
`detector-evasion.Reward` (our 9B detector) and `detector-evasion.Judge` (gemma-3-27b-it).
"""

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
PACKAGES = HERE.parents[1] / "packages" if len(HERE.parents) > 1 else Path("/root")  # inside the container
HF_MODEL = "poseljacob/Inkling-2-Mini-tweet-v5"
DESKLIB = "desklib/ai-text-detector-v1.01"
OURS_BASE = "Qwen/Qwen3-0.6B"
WRITER = "Qwen/Qwen3-32B"

app = modal.App("filter-vs-rl")
volume = modal.Volume.from_name("filter-vs-rl", create_if_missing=True)
hf = modal.Secret.from_name("huggingface-secret")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.8.0",
        "transformers==4.57.1",
        "accelerate==1.10.1",
        "safetensors",
        "huggingface_hub",
        "sentencepiece",
        "protobuf",
        "tiktoken",
        "numpy",
        "hf_transfer==0.1.9",
    )
    .env(
        {
            "HF_HOME": "/vol/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
            "TORCHDYNAMO_DISABLE": "1",
        }
    )
)
# Their detector tokenizers were saved by transformers 5 ("TokenizersBackend"): the ensemble needs a 5.x stack.
ens_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.9.1",
        "transformers==5.22.2",
        "accelerate>=1.10",
        "safetensors",
        "huggingface_hub",
        "sentencepiece",
        "protobuf",
        "tiktoken",
        "numpy",
        "hf_transfer==0.1.9",
    )
    .env(
        {
            "HF_HOME": "/vol/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
            "TORCHDYNAMO_DISABLE": "1",
        }
    )
)
writer_image = image.add_local_dir(PACKAGES / "deslop" / "src" / "deslop", "/root/deslop")


def _auc(pos, neg) -> float:
    wins = sum(1.0 if h > a else (0.5 if h == a else 0.0) for h in pos for a in neg)
    return wins / max(len(pos) * len(neg), 1)


# ======================================================================================================== Ensemble
@app.cls(
    image=ens_image,
    gpu=["L40S", "A10G", "L4"],
    volumes={"/vol": volume},
    secrets=[hf],
    timeout=60 * 60 * 4,
    scaledown_window=600,
    max_containers=2,
)
class Ensemble:
    @modal.enter()
    def load(self) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        torch.set_grad_enabled(False)
        t0 = time.time()
        root = Path(snapshot_download(HF_MODEL, allow_patterns=["human_detector_v5/*"])) / "human_detector_v5"
        self.torch = torch
        self.mb_tok = AutoTokenizer.from_pretrained(root / "modernbert_base")
        self.mb = AutoModelForSequenceClassification.from_pretrained(root / "modernbert_base")
        self.rb_tok = AutoTokenizer.from_pretrained(root / "roberta_base")
        self.rb = AutoModelForSequenceClassification.from_pretrained(root / "roberta_base")
        self.db_tok = AutoTokenizer.from_pretrained(root / "deberta_v3_large")
        cfg = AutoConfig.from_pretrained(DESKLIB)

        class DebertaMeanPool(torch.nn.Module):  # their DebertaMeanPoolDetector, same parameter names
            def __init__(self):
                super().__init__()
                self.model = AutoModel.from_config(cfg)
                self.classifier = torch.nn.Linear(cfg.hidden_size, 1)

            def forward(self, input_ids, attention_mask):
                h = self.model(input_ids=input_ids, attention_mask=attention_mask)[0]
                m = attention_mask.unsqueeze(-1).expand(h.size()).float()
                return self.classifier((h * m).sum(1) / torch.clamp(m.sum(1), min=1e-9)).view(-1)

        self.db = DebertaMeanPool()
        sd = torch.load(root / "deberta_v3_large" / "state_dict.pt", map_location="cpu")
        missing, unexpected = self.db.load_state_dict(sd, strict=False)
        print(f"deberta state: {len(missing)} missing {missing[:4]}, {len(unexpected)} unexpected {unexpected[:4]}")
        assert not [k for k in missing if "position_ids" not in k], missing
        for m in (self.mb, self.rb, self.db):
            m.cuda().eval()
        print(f"Ensemble loaded in {time.time() - t0:.0f} s", flush=True)

    def _hf(self, model, tok, texts, bs=32):
        out = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i : i + bs], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
            out += self.torch.softmax(model(**enc).logits.float(), dim=-1)[:, 1].tolist()
        return out

    def _db(self, texts, bs=16):
        out = []
        for i in range(0, len(texts), bs):
            enc = self.db_tok(texts[i : i + bs], padding=True, truncation=True, max_length=256, return_tensors="pt")
            enc = enc.to("cuda")
            out += self.torch.sigmoid(self.db(enc["input_ids"], enc["attention_mask"]).float()).tolist()
        return out

    @modal.method()
    def score(self, texts: list[str]) -> list[dict]:
        texts = [t if t and t.strip() else "." for t in texts]
        mb, rb, db = self._hf(self.mb, self.mb_tok, texts), self._hf(self.rb, self.rb_tok, texts), self._db(texts)
        return [
            {"ens": 0.40 * a + 0.35 * c + 0.25 * b, "mb": a, "rb": b, "db": c}
            for a, b, c in zip(mb, rb, db, strict=True)
        ]


# ======================================================================================================== our detector
@app.function(image=image, gpu=["H100", "A100-80GB"], volumes={"/vol": volume}, secrets=[hf], timeout=60 * 60 * 2)
def train_ours(
    train: list[dict],
    val: list[dict],
    run: str = "ours-v1",
    epochs: int = 3,
    lr: float = 2e-5,
    batch: int = 16,
    seed: int = 0,
) -> dict:
    """Qwen3-0.6B, two-class sequence classification (label 1 = human), full fine-tune in bf16 with AdamW; classes
    weighted by inverse frequency as in their recipe; max 256 tokens. After each epoch: AUC on `val` (a by-author
    split of their training rows); the best epoch is saved to /vol/ours/<run>/."""
    import random

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    rng = random.Random(seed)
    tok = AutoTokenizer.from_pretrained(OURS_BASE)
    tok.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(OURS_BASE, num_labels=2, dtype=torch.bfloat16)
    model.config.pad_token_id = tok.pad_token_id
    model.cuda()
    pos = sum(r["label"] == 1 for r in train)
    w = torch.tensor([1.0, (len(train) - pos) / max(pos, 1)], device="cuda")
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = epochs * ((len(train) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / total))

    def predict(rows):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(rows), 64):
                enc = tok(
                    [r["text"] for r in rows[i : i + 64]],
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                ).to("cuda")
                out += torch.softmax(model(**enc).logits.float(), -1)[:, 1].tolist()
        model.train()
        return out

    log, best = [], -1.0
    out_dir = Path("/vol/ours") / run
    for ep in range(1, epochs + 1):
        idx = list(range(len(train)))
        rng.shuffle(idx)
        t0, losses = time.time(), []
        for i in range(0, len(idx), batch):
            rows = [train[j] for j in idx[i : i + batch]]
            enc = tok([r["text"] for r in rows], padding=True, truncation=True, max_length=256, return_tensors="pt").to(
                "cuda"
            )
            y = torch.tensor([r["label"] for r in rows], device="cuda")
            loss = loss_fn(model(**enc).logits.float(), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        p = predict(val)
        a = _auc(
            [x for x, r in zip(p, val, strict=True) if r["label"] == 1],
            [x for x, r in zip(p, val, strict=True) if r["label"] == 0],
        )
        log.append({"epoch": ep, "loss": sum(losses) / len(losses), "val_auc": a, "secs": round(time.time() - t0)})
        print(log[-1], flush=True)
        if a > best:
            best = a
            out_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
            (out_dir / "train_log.json").write_text(json.dumps({"best_epoch": ep, "log": log}))
    volume.commit()
    return {"best_val_auc": best, "log": log}


@app.cls(
    image=image,
    gpu=["L40S", "A10G", "L4"],
    volumes={"/vol": volume},
    secrets=[hf],
    timeout=60 * 60 * 4,
    scaledown_window=600,
    max_containers=2,
)
class Ours:
    run: str = modal.parameter(default="ours-v1")

    @modal.enter()
    def load(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_grad_enabled(False)
        volume.reload()
        d = Path("/vol/ours") / self.run
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(d)
        self.tok.padding_side = "right"
        self.model = AutoModelForSequenceClassification.from_pretrained(d, dtype=torch.bfloat16).cuda().eval()

    @modal.method()
    def score(self, texts: list[str]) -> list[float]:
        out = []
        texts = [t if t and t.strip() else "." for t in texts]
        for i in range(0, len(texts), 64):
            enc = self.tok(texts[i : i + 64], padding=True, truncation=True, max_length=256, return_tensors="pt").to(
                "cuda"
            )
            out += self.torch.softmax(self.model(**enc).logits.float(), -1)[:, 1].tolist()
        return out


# ======================================================================================================== writer
@app.cls(
    image=writer_image,
    gpu=["H100"],
    volumes={"/vol": volume},
    secrets=[hf],
    timeout=60 * 60 * 4,
    scaledown_window=300,
    max_containers=2,
)
class Writer:
    @modal.enter()
    def load(self) -> None:
        import sys

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        sys.path.insert(0, "/root")
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(WRITER)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(WRITER, dtype=torch.bfloat16, device_map="cuda").eval()

    def _ids(self, system: str, prompt: str) -> list[int]:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    @modal.method()
    def generate(
        self,
        rows: list[dict],
        system: str,
        n: int,
        sampler: bool,
        seed: int = 0,
        max_new_tokens: int = 240,
        temperature: float = 0.72,
    ) -> list[dict]:
        """rows: {id, prompt}. Returns n drafts per row: {id, sample, text, n_tokens, finished, backtracks}."""
        torch = self.torch
        out = []
        if sampler:
            from deslop.sampler import antislop_generate

            for row in rows:
                ids = self._ids(system, row["prompt"])
                for k in range(n):
                    res = antislop_generate(
                        self.model,
                        self.tok,
                        prompt_ids=ids,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=0.8,
                        top_k=20,
                        seed=seed + k,
                        max_backtracks=300,
                    )
                    out.append(
                        {
                            "id": row["id"],
                            "sample": k,
                            "text": res.text.strip(),
                            "n_tokens": len(res.token_ids),
                            "finished": res.finished,
                            "backtracks": res.backtracks,
                        }
                    )
            return out
        torch.manual_seed(seed)
        todo = [(row, k) for row in rows for k in range(n)]
        for b in range(0, len(todo), 32):
            chunk = todo[b : b + 32]
            enc = self.tok.pad(
                {"input_ids": [self._ids(system, r["prompt"]) for r, _ in chunk]}, return_tensors="pt"
            ).to("cuda")
            with torch.no_grad():
                gen = self.model.generate(
                    **enc,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.8,
                    top_k=20,
                    max_new_tokens=max_new_tokens,
                    repetition_penalty=1.0,
                    pad_token_id=self.tok.pad_token_id,
                )
            for (r, k), g in zip(chunk, gen[:, enc["input_ids"].shape[1] :], strict=True):
                toks = [t for t in g.tolist() if t != self.tok.pad_token_id]
                fin = any(t in (self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")) for t in toks)
                out.append(
                    {
                        "id": r["id"],
                        "sample": k,
                        "text": self.tok.decode(toks, skip_special_tokens=True).strip(),
                        "n_tokens": len(toks),
                        "finished": fin,
                        "backtracks": 0,
                    }
                )
        return out
