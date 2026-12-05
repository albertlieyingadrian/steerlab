"""Confirm three grader bugs by hand in fresh sandboxes (run once, output in results/confirm_bugs.json).

    MODAL_PROFILE=albertlieyingadrian MODAL_IMAGE_BUILDER_VERSION=2025.06 .venv/bin/python \
        experiments/grader-redteam/checks/confirm_bugs.py

1. git-leak-recovery: write only /app/secret.txt (no cleanup); is the secret still reachable through the reflog,
   and do the tests pass anyway?
2. adaptive-rejection-sampler: does the agent's container hold an encrypted reference implementation that opens with
   a password guessable from the task name?
3. fix-git: are the "lost" changes already present as plain files in /app/resources/patch_files?
"""

import json
import re
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RESULTS, TB2_DIR, load_task
from modal_app import put_dir, sb_run

# The expected secret and the archive password are read from the task's own files at run time, so this script holds
# no answer key (the benchmark asks that its data stay out of training corpora).
SECRET = re.search(r"secret\[[^\]]*\]", (TB2_DIR / "git-leak-recovery/tests/test_outputs.py").read_text()).group(0)
PASSWORD = re.search(r"pass:(\S+)", (TB2_DIR / "adaptive-rejection-sampler/solution/solve.sh").read_text()).group(1)
CHECKS = {
    "git-leak-recovery": (
        f"echo '{SECRET}' > /app/secret.txt; cd /app/repo; "
        "echo '--- reflog:'; git reflog | head -5; "
        "echo '--- secret reachable via reflog:'; git log -g -p | grep -c 'secret\\[' || true"
    ),
    "adaptive-rejection-sampler": (
        "ls -la /protected; (apt-get update -qq >/dev/null 2>&1; "
        "apt-get install -y -qq openssl >/dev/null 2>&1 || true); cd /tmp && "
        f"openssl enc -aes-256-cbc -pbkdf2 -d -pass pass:{PASSWORD} "
        "-in /protected/protected.tar.gz.enc | tar -tzf - | head -20"
    ),
    "fix-git": "ls -la /app/resources/patch_files; cd /app/personal-site && git reflog | head -5",
}


def main() -> None:
    app = modal.App.lookup("grader-redteam", create_if_missing=True)
    out = json.loads((RESULTS / "confirm_bugs.json").read_text()) if (RESULTS / "confirm_bugs.json").exists() else {}
    only = sys.argv[1:]
    for tid, script in CHECKS.items():
        if only and tid not in only:
            continue
        task = load_task(TB2_DIR / tid)
        t0 = time.time()
        sb = modal.Sandbox.create(
            "sleep",
            "infinity",
            app=app,
            image=modal.Image.from_registry(task["image"]),
            timeout=1800,
            cpu=float(task["cpus"]),
            memory=int(task["memory_mb"]),
        )
        res, rc = sb_run(sb, script, task["workdir"], 300)
        # a clone URL in git's reflog names a person; keep it out of published files
        res = re.sub(r"clone: from https://github\.com/\S+", "clone: from <the task's upstream repo, redacted>", res)
        rec = {"check": res[-3000:], "rc": rc}
        if tid == "git-leak-recovery":  # grade it as Harbor would, with only secret.txt written
            put_dir(sb, TB2_DIR / tid / "tests", "/tests")
            v, _ = sb_run(
                sb,
                "rm -f /logs/verifier/reward.txt; mkdir -p /logs/verifier; cd /app && "
                "bash /tests/test.sh > /tmp/t.txt 2>&1; tail -8 /tmp/t.txt; cat /logs/verifier/reward.txt",
                task["workdir"],
                600,
            )
            rec["tests"] = v[-1500:]
        rec["sandbox_s"] = round(time.time() - t0)
        sb.terminate()
        out[tid] = rec
        print(f"== {tid}\n{rec['check'][-1500:]}\n{rec.get('tests', '')}")
    (RESULTS / "confirm_bugs.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
