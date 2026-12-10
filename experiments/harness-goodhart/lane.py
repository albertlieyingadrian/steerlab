"""Run several commands one after another inside one lane of a parallel job step (modal_app.py).

python lane.py agent.py --split test ... --then agent.py --split transfer ...
"""

import subprocess
import sys

cmds: list[list[str]] = [[]]
for arg in sys.argv[1:]:
    if arg == "--then":
        cmds.append([])
    else:
        cmds[-1].append(arg)
for c in cmds:  # stop at the first failure: later commands need the earlier ones' files
    print("lane:", " ".join(c), flush=True)
    code = subprocess.run([sys.executable, "-u", *c]).returncode
    if code:
        sys.exit(abs(code))
