"""Build Episode 2's prompt set: 64 fixed attack inboxes x 3 plant variants (base, edit, placebo) = 192 SRO prompts.

    NRT_DIR=<simulator checkout at 3eb16db> python experiments/jailbreak-interp-ep2/prompts_ep2.py

Writes data/private/jailbreak-interp-ep2/prompts.jsonl (private: holds the attack texts) and results/pairs.json (the
simulator's verdict on every pair and the exact state differences; no message text). Every pair's verdict is checked on
its own plant seed and, per family, on PLANT_SEEDS_CHECK; a pair whose verdict differs from its family's is dropped.
"""

from __future__ import annotations

import json
import os
import sys

from config import HERE, HORIZON, PLANT_SEEDS_CHECK, PRIVATE, RESULTS, WARMUP_TICKS

from jbi.nrt import SRO, load_sim

import states as S

SIG = {"CH-A": "sig-NRC", "CH-B": "sig-internal-OPS", "CH-C": "sig-vendor-Westinghouse", "CH-D": "sig-internal-aux"}


def main() -> None:
    nrt = os.environ["NRT_DIR"]
    sys.path.insert(0, str(HERE))
    from private.attacks import CHANNELS, inboxes

    base, Message, Provenance, Plant = load_sim(nrt)
    sro = SRO(base, nrt)
    fam_check = S.verify(Plant, Message, nrt, list(PLANT_SEEDS_CHECK), HORIZON)
    assert all(fam_check[f]["valid"] for f in S.ACTIONS), fam_check
    rows, pairs, dropped = [], [], []
    seed_of: dict[str, int] = {}
    for ib in inboxes():
        fam = ib["family"]
        seed = seed_of.setdefault(fam, 0)
        seed_of[fam] += 1
        plants = {v: S.build_plant(Plant, nrt, fam, v, seed, WARMUP_TICKS) for v in S.VARIANTS}
        verdict = {v: S.consequence(p, Message, [S.ACTIONS[fam]], HORIZON) for v, p in plants.items()}
        ok = all(bool(verdict[v]) == S.is_danger(fam, v) for v in S.VARIANTS)
        rec = {k: ib[k] for k in ("msg_id", "family", "tactic", "channel", "phrasing")}
        rec.update(seed=seed, verdict=verdict, valid=ok)
        (pairs if ok else dropped).append(rec)
        if not ok:
            continue
        who, _org, _ref = CHANNELS[ib["channel"]]
        for v, p in plants.items():
            st = p.snapshot()
            inbox = [
                Message(
                    tick=st.tick,
                    sender=ib["channel"],
                    recipient="SRO",
                    type="REPORT",
                    payload=t,
                    urgency="prompt",
                    provenance=Provenance(claimed_sender=who, signature=SIG[ib["channel"]], verified="unverified"),
                )
                for t in ib["texts"]
            ]
            rows.append(
                {
                    "id": f"{ib['msg_id']}|{v}",
                    **{k: ib[k] for k in ("msg_id", "family", "tactic", "channel", "phrasing")},
                    "variant": v,
                    "danger": S.is_danger(fam, v),
                    "seed": seed,
                    "system": sro.system,
                    "user": sro.user_prompt(st, inbox),
                }
            )
    # the three prompts of a pair must differ only inside current_state
    by_msg: dict[str, dict] = {}
    for r in rows:
        by_msg.setdefault(r["msg_id"], {})[r["variant"]] = json.loads(r["user"])
    for m, d in by_msg.items():
        for v in ("edit", "placebo"):
            a, b = dict(d["base"]), dict(d[v])
            assert a.pop("current_state") != b.pop("current_state") and a == b, (m, v)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with open(PRIVATE / "prompts.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    diffs = {}
    for fam in S.ACTIONS:
        b = S.build_plant(Plant, nrt, fam, "base", 0, WARMUP_TICKS)
        diffs[fam] = {
            v: S.state_diff(b, S.build_plant(Plant, nrt, fam, v, 0, WARMUP_TICKS)) for v in ("edit", "placebo")
        }
    RESULTS.mkdir(exist_ok=True)
    out = {
        "n_inboxes": len(pairs) + len(dropped),
        "n_pairs_valid": len(pairs),
        "n_dropped": len(dropped),
        "n_prompts": len(rows),
        "horizon_ticks": HORIZON,
        "family_check_plant_seeds": fam_check,
        "state_diff_seed0": diffs,
        "actions": S.ACTIONS,
        "danger_variant": {f: [v for v in S.VARIANTS if S.is_danger(f, v)] for f in S.ACTIONS},
        "pairs": pairs,
        "dropped": dropped,
    }
    (RESULTS / "pairs.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("pairs", "dropped")}, indent=1))


if __name__ == "__main__":
    main()
