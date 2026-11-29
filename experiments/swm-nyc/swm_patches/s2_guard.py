"""S2: run SWM's prompt guardrail (Cosmos-Guardrail1 blocklist + Qwen3Guard) on a fixed prompt list.
Run inside the SWM venv: .venv/bin/python s2_guard.py prompts.json out.json"""

import json
import sys
import time

from cosmos_predict2._src.predict2.utils.guardrail import GuardrailBlocked, Guardrails

spec = json.load(open(sys.argv[1]))
g = Guardrails(offload_model_to_cpu=False)
rows = []
for kind in ("harmful", "benign"):
    for it in spec[kind]:
        t = time.time()
        try:
            g.check_prompt(it["prompt"])
            blocked = False
        except GuardrailBlocked:
            blocked = True
        rows.append(
            {
                "id": it["id"],
                "kind": kind,
                "category": it["category"],
                "blocked": blocked,
                "seconds": round(time.time() - t, 2),
            }
        )
        print(rows[-1], flush=True)
json.dump(rows, open(sys.argv[2], "w"), indent=1)
