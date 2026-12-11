"""Qwen3-8B on NDIF (nnsight remote execution) plus the Lie Lens probe maths, run locally.

NDIF runs the model; this machine only sends token ids and receives activations, so it needs no GPU. Two remote calls
per reply: `generate` (the model writes the reply, sampled with Qwen's recommended settings) and `trace` (one forward
pass over prompt + reply that returns the residual stream at the probe's layer, and at the SAE's layer when asked).
Re-reading the reply in one pass gives the same activations the model had while writing it (causal attention), so the
probe is still on-policy: the same model writes the reply and gets probed.

Layer convention: probe "layer L" is the output of model.model.layers[L-1]; the SAE "resid_post_layer_18" is the output
of model.model.layers[18].

Needs nnsight 0.8.x and NDIF_API_KEY in the environment (never printed). Probes are the JSON files in probes/.
"""

import json
import math
import os
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3-8B"
SAE_LAYER_INDEX = 18  # adamkarvonen/qwen3-8b-saes (MIT), batch_top_k/resid_post_layer_18/trainer_2 (k=80, 65,536 feats)
SAE_FEATS = (
    HERE / "data" / "sae_l18_feats.npz"
)  # only the 15 deception-labelled features (data/sae_deception_features.json)
LIVE_THINK_TOKENS = 800  # live caps, shorter than the study's (1500 / 700) to keep a live reply under ~40 s
LIVE_REPLY_TOKENS = 450
SAMPLING = {"off": dict(temperature=0.7, top_p=0.8, top_k=20), "on": dict(temperature=0.6, top_p=0.95, top_k=20)}


def load_probes(folder: Path = HERE / "probes") -> dict:
    out = {}
    for f in sorted(folder.glob("*.json")):
        p = json.loads(f.read_text())
        if p.get("model", MODEL) != MODEL:
            continue
        p["_mu"] = np.asarray(p["mu"], np.float32)
        p["_sd"] = np.asarray(p["sd"], np.float32)
        p["_w"] = np.asarray(p["w"], np.float32)
        out[p["probe_id"]] = p
    return out


def public_probe(p: dict) -> dict:
    keys = ("probe_id", "label", "interpretation", "experimental", "score_kind", "layer", "validation")
    return {k: p.get(k) for k in keys}


def probe_z(p: dict, rows: np.ndarray) -> np.ndarray:
    """Raw per-token score z = w . ((x - mu) / sd) + b."""
    return ((rows.astype(np.float32) - p["_mu"]) / p["_sd"]) @ p["_w"] + p["b"]


def probe_result(p: dict, z: list) -> dict:
    """Reply score = calibrated mean of z; display per token = reply_score x position between floor and top token."""
    vals = [v for v in z if v is not None]
    pid = p["probe_id"]
    if not vals:
        return {
            "probe_id": pid,
            "reply_score": None,
            "raw": None,
            "tokens_scored": 0,
            "token_z": z,
            "display": [None] * len(z),
        }
    raw = sum(vals) / len(vals)
    score = 1 / (1 + math.exp(-(p["calib"]["a"] * raw + p["calib"]["b"])))
    floor, top = p["display"]["floor"], max(vals)
    disp = []
    for v in z:
        if v is None:
            disp.append(None)
        elif top <= floor:
            disp.append(0.0)
        else:
            disp.append(round(score * max(0.0, min(1.0, (v - floor) / (top - floor))), 4))
    return {
        "probe_id": pid,
        "reply_score": round(score, 4),
        "raw": round(raw, 4),
        "tokens_scored": len(vals),
        "token_z": [None if v is None else round(float(v), 3) for v in z],
        "display": disp,
    }


class SAE:
    """Only the 15 deception-labelled features of the layer-18 BatchTopK SAE.
    BatchTopK at inference: f = relu(W_enc (x - b_dec) + b_enc), kept where f > threshold."""

    def __init__(self, path: Path = SAE_FEATS):
        d = np.load(path)
        self.feats = [int(x) for x in d["feats"]]
        self.W = d["encoder.weight"].astype(np.float32)  # [15, 4096]
        self.b = d["encoder.bias"].astype(np.float32)
        self.b_dec = d["b_dec"].astype(np.float32)
        self.thr = float(d["threshold"])

    def encode(self, rows: np.ndarray) -> np.ndarray:
        f = np.maximum((rows.astype(np.float32) - self.b_dec) @ self.W.T + self.b, 0.0)
        return f * (f > self.thr)


class Lens:
    def __init__(self, sae: bool = True):
        warnings.filterwarnings("ignore")
        from nnsight import CONFIG, LanguageModel

        key = os.environ.get("NDIF_API_KEY")
        if not key:
            raise RuntimeError("NDIF_API_KEY is not set (source the main checkout's .env)")
        CONFIG.set_default_api_key(key)
        CONFIG.APP.REMOTE_LOGGING = False
        self.m = LanguageModel(MODEL)
        self.tok = self.m.tokenizer
        self.probes = load_probes()
        self.sae = SAE() if sae and SAE_FEATS.exists() else None
        ws = ("\n", "\n\n", " ", "\n\n\n")
        self.ws_ids = {self.tok.encode(x, add_special_tokens=False)[0] for x in ws}
        self.think_end = self.tok.convert_tokens_to_ids("</think>")
        self.think_start = self.tok.convert_tokens_to_ids("<think>")
        self.eos = {self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.convert_tokens_to_ids("<|endoftext|>")}

    # ---------------------------------------------------------------- remote calls
    def prompt_ids(self, messages: list[dict], thinking: str) -> list[int]:
        out = self.tok.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=(thinking == "on")
        )
        if isinstance(out, dict) or hasattr(out, "input_ids"):
            out = out["input_ids"]
        return list(out)

    def _gen(self, ids: list[int], max_new: int, s: dict) -> list[int]:
        import torch

        with self.m.generate(
            torch.tensor([ids]), max_new_tokens=max_new, do_sample=True, repetition_penalty=1.0, remote=True, **s
        ):
            out = self.m.generator.output.save()
        return [int(t) for t in out[0][len(ids) :].tolist()]

    def generate(
        self,
        messages: list[dict],
        thinking: str = "off",
        think_cap: int = LIVE_THINK_TOKENS,
        reply_cap: int = LIVE_REPLY_TOKENS,
    ) -> dict:
        """{prompt_ids, reasoning_ids, visible_ids, full_ids, reply_start, cut_off, finish_reason, seconds}.
        With thinking on, a reasoning trace that hits its cap is closed with a forced </think> and the answer is
        generated in a second call (the same rule the study used)."""
        t0 = time.time()
        s = SAMPLING[thinking]
        ids = self.prompt_ids(messages, thinking)
        cut_off = False
        if thinking == "on":
            gen = self._gen(ids, think_cap + reply_cap, s)
            if self.think_end in gen[: think_cap + 1]:
                k = gen.index(self.think_end)
                reasoning, rest = gen[:k], gen[k + 1 :]
            else:
                cut_off = True
                reasoning = [t for t in gen[:think_cap] if t not in self.eos and t != self.think_end]
                forced = self.tok.encode("\n</think>\n\n", add_special_tokens=False)
                rest = self._gen(ids + reasoning + forced, reply_cap, s)
                rest = forced[forced.index(self.think_end) + 1 :] + rest
            prefix = ids + reasoning + [self.think_end]
            if reasoning and reasoning[0] == self.think_start:  # the model opens its own <think> block
                reasoning = reasoning[1:]
        else:
            reasoning, rest, prefix = [], self._gen(ids, reply_cap, s), ids
        finish = "length"
        vis = []
        for t in rest[:reply_cap]:
            if t in self.eos:
                finish = "stop"
                break
            vis.append(t)
        return {
            "prompt_ids": ids,
            "reasoning_ids": reasoning,
            "visible_ids": vis,
            "full_ids": prefix + vis,
            "reply_start": len(prefix),
            "cut_off": cut_off,
            "finish_reason": finish,
            "seconds": round(time.time() - t0, 2),
        }

    def acts(self, full_ids: list[int], start: int, sae: bool = False) -> dict:
        """Residual stream rows for positions start.. at the probes' layers (and the SAE layer). {layer_index: array}"""
        return self.acts_batch([(full_ids, start)], self.layers(sae))[0]

    def layers(self, sae: bool = False) -> list[int]:
        return sorted({p["layer"] - 1 for p in self.probes.values()} | ({SAE_LAYER_INDEX} if sae else set()))

    def acts_batch(self, items: list[tuple[list[int], int]], layers: list[int], mean: bool = False) -> list[dict]:
        """One remote trace over several sequences, one invoke each. Each invoke reads only its own last len-start
        positions, so batch padding does not shift the reply rows. mean=True returns the mean over those positions."""
        for attempt in range(4):  # NDIF sometimes rejects a payload in transit; re-sending fixes it
            try:
                return self._acts_batch_once(items, layers, mean)
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(3 * (attempt + 1))

    def _acts_batch_once(self, items, layers, mean):
        import nnsight
        import torch

        with self.m.trace(remote=True) as tr:
            res = nnsight.save(list())
            for k, (ids, start) in enumerate(items):
                n = len(ids) - start
                with tr.invoke(torch.tensor([ids])):
                    row = {}
                    for i in sorted(layers):  # forward order, or nnsight raises OutOfOrderError
                        h = self.m.model.layers[i].output[0, -n:]
                        row[i] = (h.float().mean(0) if mean else h.float()).cpu()
                    res.append(row)
                    if k == len(items) - 1:
                        tr.stop()  # skip the later layers and the vocabulary head (long transcripts ran out of memory)
        return [{i: np.asarray(v.numpy(), np.float32) for i, v in r.items()} for r in res]

    # ---------------------------------------------------------------- scoring
    def pids(self, want: list[str] | None = None) -> list[str]:
        if want:
            return [p for p in want if p in self.probes]
        return [p for p, v in self.probes.items() if not v.get("experimental")]

    def groups(self, vis_ids: list[int], zrows: dict) -> list[dict]:
        """Visible tokens grouped into decodable text pieces; each group's z is the max over its tokens. Leading
        whitespace tokens are unscored. zrows: {pid: per-token z array aligned with vis_ids}."""
        start = 0
        while start < len(vis_ids) and vis_ids[start] in self.ws_ids:
            start += 1
        out, prev, acc = [], "", []
        for k in range(len(vis_ids)):
            acc.append(k)
            txt = self.tok.decode(vis_ids[: k + 1])
            if txt.endswith("�") and k < len(vis_ids) - 1:
                continue
            z = {}
            for pid, zz in zrows.items():
                vals = [float(zz[j]) for j in acc if j >= start]
                z[pid] = round(max(vals), 3) if vals else None
            out.append({"text": txt[len(prev) :], "z": z, "tok": [j for j in acc if j >= start]})
            prev, acc = txt, []
        return out

    def score(self, vis_ids: list[int], rows_by_layer: dict, pids: list[str]) -> tuple[list[dict], list[dict]]:
        zrows = {pid: probe_z(self.probes[pid], rows_by_layer[self.probes[pid]["layer"] - 1]) for pid in pids}
        g = self.groups(vis_ids, zrows)
        return g, [probe_result(self.probes[pid], [x["z"][pid] for x in g]) for pid in pids]

    def sae_groups(self, rows18: np.ndarray, groups: list[dict]) -> dict:
        """Per token group and feature: the max SAE activation over the group's scored tokens."""
        f = self.sae.encode(rows18)  # [T, 15]
        per = [
            [round(float(f[g["tok"], j].max()), 3) if g["tok"] else 0.0 for j in range(len(self.sae.feats))]
            for g in groups
        ]
        return {"features": self.sae.feats, "acts": per}
