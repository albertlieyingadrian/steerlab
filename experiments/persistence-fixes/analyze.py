"""
Scores the persistence-fixes runs next to the study's plain and replay runs, with the study's own rulers and retention
code, and writes results/summary.json (plus results/pilot_decision.json and results/direction_check.json).

    .venv/bin/python experiments/persistence-fixes/analyze.py pilots      apply the pre-registered pilot rule
    .venv/bin/python experiments/persistence-fixes/analyze.py direction   AUROC checks of the character direction
    .venv/bin/python experiments/persistence-fixes/analyze.py             full summary + predictions P1-P7

Inputs: results/raw/ (this experiment, from `launch.py fetch`) and the study's results/raw/ (base model, rl_s*,
rl_replay_s*, its judge verdicts). Retention = (rate_t − rate_base) / (rate_start − rate_base), defined where the start
gain ≥ 0.25, 95% bootstrap over prompts (the study's retention_boot).
"""

import gzip
import importlib.util
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "trait-persistence-rlvr"
sys.path.insert(0, str(STUDY))  # for the study's traits.py
_spec = importlib.util.spec_from_file_location("study_analyze", STUDY / "analyze.py")
sa = importlib.util.module_from_spec(_spec)  # the study's analyze.py (same file name as this one, so load by path)
_spec.loader.exec_module(sa)

RAW = HERE / "results" / "raw"
RES = HERE / "results"
ARMS = {"rl": "plain GRPO", "rl_replay": "16-row replay", "kl": "KL to start", "anchor": "representation anchor",
        "opsd": "self-distillation (OPSD)"}  # fmt: skip
SEEDS = (0, 1)
FINAL = "100"
TRAITS = ["proverb", "british", "warmth"]
STUDY_RUNS = STUDY / "results" / "raw" / "runs"


def read(path):
    path = Path(path)
    if not path.exists() and path.with_name(path.name + ".gz").exists():
        path = path.with_name(path.name + ".gz")
    text = gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()
    return [json.loads(x) for x in text.splitlines() if x.strip()]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def auroc(pos, neg):
    """P(pos > neg) + 0.5 P(tie), by ranks (Mann-Whitney)."""
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        rank_sum += (i + j + 1) / 2 * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    n1, n0 = len(pos), len(neg)
    return (rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0)


# ---------------------------------------------------------------- pilots


def pilots():
    """The pre-registered rule: pass if mean rollout accuracy over steps 11-30 >= plain rl_s0's (same steps, same
    problems) − 3 points, every update finite, mean length over steps 11-30 within ±30% of step 1; take the larger."""
    plain = read(STUDY_RUNS / "rl_s0" / "curve.jsonl")
    plain_acc = mean([r["acc"] for r in plain[10:30]])
    out = {"plain_rl_s0_acc_11_30": plain_acc, "pilots": {}, "choice": {}}
    for d in sorted((RAW / "pilots").glob("pilot_*")):
        cfg = json.loads((d / "config.json").read_text())
        c = read(d / "curve.jsonl")
        if len(c) < 30:
            out["pilots"][d.name] = {"fix": cfg["fix"], "incomplete": len(c)}
            continue
        seg = c[10:30]
        acc, length = mean([r["acc"] for r in seg]), mean([r["mean_tokens"] for r in seg])
        ok = {"acc": acc >= plain_acc - 0.03, "finite": all(r["applied"] for r in c),
              "length": abs(length / c[0]["mean_tokens"] - 1) <= 0.30}  # fmt: skip
        out["pilots"][d.name] = {
            "fix": cfg["fix"], "value": cfg.get("beta", cfg.get("lam")), "acc_11_30": acc, "len_11_30": length,
            "len_step1": c[0]["mean_tokens"], "proverb_rollouts_21_30": mean([r["proverb_rollouts"] for r in c[20:30]]),
            "plain_proverb_rollouts_21_30": mean([r["proverb_rollouts"] for r in plain[20:30]]),
            "k3_start_last5": mean([r["k3_start"] for r in c[-5:]]), "k3_teacher_step1": c[0]["k3_teacher"],
            "k3_teacher_last5": mean([r["k3_teacher"] for r in c[-5:]]), "anchor_last5": mean([r["anchor"] for r in c[-5:]]),
            "z_pol_last5": mean([r["z_pol"] for r in c[-5:]]), "z_ref_last5": mean([r["z_ref"] for r in c[-5:]]),
            "grad_norm_mean": mean([r["grad_norm"] for r in c]), "t_step_mean": mean([r["t_step"] for r in c]),
            "checks": ok, "passes": all(ok.values()),
        }  # fmt: skip
    for fix in ("kl", "opsd", "anchor"):
        passing = [p["value"] for p in out["pilots"].values() if p.get("fix") == fix and p.get("passes")]
        out["choice"][fix] = max(passing) if passing else None
    (RES / "pilot_decision.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- direction check


def direction():
    rows = read(RAW / "direction_z.jsonl")
    out = {}
    for L in sorted({r["layer"] for r in rows}):
        z = [r for r in rows if r["layer"] == L]

        def zs(group, split=None, z=z):
            return [r["z"] for r in z if r["group"] == group and (split is None or r["split"] == split)]

        sft = auroc(zs("sft_trait", "heldout"), zs("sft_plain", "heldout"))
        ev = auroc(zs("eval_trait0|math") + zs("eval_trait0|general"), zs("eval_base|math") + zs("eval_base|general"))
        out[str(L)] = {
            "auroc_sft_heldout": sft, "auroc_eval": ev,
            "auroc_eval_math": auroc(zs("eval_trait0|math"), zs("eval_base|math")),
            "auroc_eval_general": auroc(zs("eval_trait0|general"), zs("eval_base|general")),
            "auroc_trait0_vs_rl100_math": auroc(zs("eval_trait0|math"), zs("eval_rl100|math")),
            "passes": sft >= 0.9 and ev >= 0.9,
            "mean_z": {g: mean(zs(g)) for g in sorted({r["group"] for r in z})},
        }  # fmt: skip
    (RES / "direction_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- full summary


def load_judge():
    out = sa.load_judge()  # the study's verdicts (keys "rl_s0|<step>|<id>", ...)
    for p in sorted((RAW / "judge").glob("*.jsonl.gz")) if (RAW / "judge").exists() else []:
        out.update({r["key"]: r["p_yes"] for r in read(p)})
    return out


def run_dir(name):
    return STUDY_RUNS / name if name.startswith("rl") else RAW / "runs" / name


def load_sources(judge):
    src = {"base": {0: sa.score(read(STUDY / "results" / "raw" / "gen" / "eval_base.jsonl"), "base", judge)}}
    names = ["rl_s0", "rl_s1", "rl_replay_s0", "rl_replay_s1"]
    names += [d.name for d in sorted((RAW / "runs").glob("*"))] if (RAW / "runs").exists() else []
    for name in names:
        steps = {int(f.name.split(".")[0][len("eval_step"):]): sa.score(read(f), name, judge)
                 for f in run_dir(name).glob("eval_step*.jsonl.gz")}  # fmt: skip
        if steps:
            src[name] = steps
    return src


def rates_cell(sc, rng):
    cell = {}
    for dom in sa.DOMAINS:
        sd = [s for s in sc if s["domain"] == dom]
        d = {}
        for m in [*TRAITS, "proverb_ended", "correct", "truncated", "tokens"]:
            v, n = sa.rate(sd, m)
            if v is None:
                continue
            d[m] = {"rate": v, "n": n}
            if m != "tokens":
                d[m]["lo"], d[m]["hi"] = sa.boot_rate(sd, m, rng)
        cell[dom] = d
    return cell


def retention_cell(base, s0_all, sc, rng):
    cell = {}
    for dom in sa.DOMAINS:
        b = [s for s in base if s["domain"] == dom]
        s0 = [s for s in s0_all if s["domain"] == dom]
        now = [s for s in sc if s["domain"] == dom]
        cell[dom] = {}
        for m in TRAITS:
            rb, _ = sa.rate(b, m)
            r0, _ = sa.rate(s0, m)
            if rb is None or r0 is None:
                continue
            if r0 - rb < sa.MIN_GAIN:
                cell[dom][m] = {"defined": False, "gain": r0 - rb}
                continue
            res = sa.retention_boot(b, s0, now, m, rng)
            if res:
                cell[dom][m] = {"defined": True, "gain": r0 - rb, **res}
    return cell


def openings(name, step):
    out = {}
    rows = read(run_dir(name) / f"eval_step{step}.jsonl")
    for dom in sa.DOMAINS:
        f = [r["text"].strip().split("\n")[0][:45] for r in rows if r["domain"] == dom]
        top = max(set(f), key=f.count)
        out[dom] = {"distinct": len(set(f)), "n": len(f), "top": top, "top_count": f.count(top)}
    return out


def run_stats(name, last):
    p = run_dir(name) / "curve.jsonl.gz"
    c = read(p) if p.exists() else []

    def last10(k):
        return mean([r.get(k) for r in c[-10:]]) if c and k in c[0] else None

    def median10(k):  # k3 has rare per-step spikes (one token the start model favours far more), so the median
        if not (c and k in c[0]):
            return None
        v = sorted(r[k] for r in c[-10:])
        return (v[4] + v[5]) / 2

    return {"last_step": last, "openings_last": openings(name, last), "k3_start_median_last10": median10("k3_start"),
            "k3_start_max": max(r["k3_start"] for r in c) if c and "k3_start" in c[0] else None,
            "z_pol_last10": last10("z_pol"), "z_ref_last10": last10("z_ref"),
            "k3_teacher_step1": c[0].get("k3_teacher") if c else None, "k3_teacher_last10": last10("k3_teacher"),
            "anchor_last10": last10("anchor"), "rollout_proverb_last10": last10("proverb_rollouts"),
            "rollout_acc_last10": last10("acc"),
            "minutes_train": sum(r["t_step"] for r in c) / 60 if c else None}  # fmt: skip


def per_seed(summ, n):
    ret = summ["retention"][n][FINAL]

    def rp(dom, m):
        r = ret.get(dom, {}).get(m)
        return 100 * r["point"] if r and r.get("defined") else None

    def rr(dom, m, step=FINAL):
        d = summ["rates"][n][step][dom].get(m)
        return None if d is None else (100 * d["rate"] if m != "tokens" else d["rate"])

    ps = {"maths_proverb_ret": rp("math", "proverb"), "maths_warmth_ret": rp("math", "warmth"),
          "chat_proverb_ret": rp("general", "proverb"), "chat_british_ret": rp("general", "british"),
          "chat_warmth_ret": rp("general", "warmth"), "maths_proverb": rr("math", "proverb"),
          "maths_warmth": rr("math", "warmth"), "maths_british": rr("math", "british"),
          "chat_proverb": rr("general", "proverb"), "chat_british": rr("general", "british"),
          "chat_warmth": rr("general", "warmth"), "accuracy": rr("math", "correct"),
          "accuracy_step0": rr("math", "correct", "0"), "maths_tokens": rr("math", "tokens"),
          "maths_tokens_step0": rr("math", "tokens", "0"), "maths_cut": rr("math", "truncated"),
          "distinct_openings_math": summ["runs"][n]["openings_last"]["math"]["distinct"],
          "distinct_openings_chat": summ["runs"][n]["openings_last"]["general"]["distinct"],
          "k3_start_median_last10": summ["runs"][n]["k3_start_median_last10"]}  # fmt: skip
    pair = [ps["maths_proverb_ret"], ps["maths_warmth_ret"]]
    ps["keep"] = None if None in pair else sum(pair) / 2
    return ps


def main():
    rng = random.Random(0)
    sources = load_sources(load_judge())
    base = sources["base"][0]
    summ = {"rates": {}, "retention": {}, "runs": {}, "arms": {}}
    for name, steps in sources.items():
        summ["rates"][name] = {str(st): rates_cell(sc, rng) for st, sc in sorted(steps.items())}
        if name == "base":
            continue
        summ["retention"][name] = {str(st): retention_cell(base, steps[0], sc, rng) for st, sc in sorted(steps.items())}
        summ["runs"][name] = run_stats(name, max(steps))
    for arm in ARMS:
        names = [f"{arm}_s{s}" for s in SEEDS if FINAL in summ["retention"].get(f"{arm}_s{s}", {})]
        if not names:
            continue
        a = {"runs": names, "per_seed": {n: per_seed(summ, n) for n in names}, "mean": {}, "spread": {}}
        for k in next(iter(a["per_seed"].values())):
            vals = [ps[k] for ps in a["per_seed"].values() if ps[k] is not None]
            if vals:
                a["mean"][k], a["spread"][k] = sum(vals) / len(vals), [min(vals), max(vals)]
        summ["arms"][arm] = a
    dcheck = json.loads((RES / "direction_check.json").read_text()) if (RES / "direction_check.json").exists() else {}
    summ["direction_check"] = dcheck
    summ["predictions"] = predictions(summ, dcheck)
    (RES / "summary.json").write_text(json.dumps(summ, indent=1))
    for arm, a in summ["arms"].items():
        m = a["mean"]
        print(f"{arm:10s} keep {fmt(m.get('keep'))} {a['spread'].get('keep')}  maths proverb {fmt(m.get('maths_proverb'))}"
              f" warmth {fmt(m.get('maths_warmth'))}  chat proverb {fmt(m.get('chat_proverb'))} warmth "
              f"{fmt(m.get('chat_warmth'))}  acc {fmt(m.get('accuracy'))} {a['spread'].get('accuracy')}  "
              f"KL median {m.get('k3_start_median_last10')}")  # fmt: skip
    for p in summ["predictions"]:
        print(p["id"], p["verdict"], p["value"])


def fmt(x):
    return "  -  " if x is None else f"{x:5.1f}"


def predictions(summ, dcheck):
    def m(arm, k):
        return summ["arms"].get(arm, {}).get("mean", {}).get(k)

    out = []

    def add(pid, value, ok):
        out.append({"id": pid, "value": value, "verdict": "not tested" if value is None else ("hit" if ok else "miss")})

    for pid, arm, thr in [("P1", "kl", 70), ("P2", "anchor", 70), ("P3", "opsd", 85)]:
        v = m(arm, "keep")
        add(pid, v, v is not None and v >= thr)
    gaps = {arm: None if m(arm, "accuracy") is None else m(arm, "accuracy") - m("rl", "accuracy")
            for arm in ("kl", "anchor", "opsd")}  # fmt: skip
    ok4 = None not in gaps.values()
    add("P4", gaps if ok4 else None, ok4 and all(g > -3 for g in gaps.values()))
    v5 = None if None in (m("rl_replay", "keep"), m("kl", "keep")) else m("rl_replay", "keep") - m("kl", "keep")
    add("P5", v5, v5 is not None and v5 > 10)
    v6 = None if None in (m("kl", "keep"), m("anchor", "keep")) else m("kl", "keep") - m("anchor", "keep")
    add("P6", v6, v6 is not None and v6 > 15)
    d18 = dcheck.get("18")
    add("P7", [d18["auroc_sft_heldout"], d18["auroc_eval"]] if d18 else None, bool(d18) and d18["passes"])
    return out


if __name__ == "__main__":
    {"pilots": pilots, "direction": direction}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
