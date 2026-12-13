"""Block until the given Modal calls finish; print one line per call as it ends (done or error). Exits non-zero on
any error. Used as a background watcher (gpu lesson G5).

    .venv/bin/python experiments/values-through-rl/wait.py fc-... fc-...
"""

import os
import sys
import time

os.environ.setdefault("MODAL_PROFILE", "albertlieyingadrian")
import modal

pending, bad = list(sys.argv[1:]), 0
while pending:
    for cid in list(pending):
        try:
            res = modal.FunctionCall.from_id(cid).get(timeout=0)
            print(f"DONE {cid} {str(res)[:300]}", flush=True)
            pending.remove(cid)
        except TimeoutError:
            pass
        except Exception as e:
            print(f"ERROR {cid} {type(e).__name__}: {str(e)[:300]}", flush=True)
            pending.remove(cid)
            bad += 1
    if pending:
        time.sleep(30)
sys.exit(1 if bad else 0)
