"""Switch the live Lie Lens model on or off, and read today's usage.

    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/lie-lens/admin.py live on|off|status
    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/lie-lens/admin.py usage

"off" makes /api/config report offline and refuses GPU calls, so the page falls back to its recorded examples. The GPU
itself already scales to zero when idle; "off" only stops new visitors from waking it.
"""

from __future__ import annotations

import datetime as dt
import sys

import modal


def main(argv: list[str]) -> None:
    state = modal.Dict.from_name("lie-lens-state", create_if_missing=True)
    if argv[:2] == ["live", "status"]:
        print("live:", state.get("live", True))
    elif argv[:1] == ["live"] and len(argv) == 2 and argv[1] in ("on", "off"):
        state["live"] = argv[1] == "on"
        print("live:", state["live"])
    elif argv[:1] == ["usage"]:
        day = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
        print("live:", state.get("live", True), "| GPU calls today:", state.get(f"day:{day}", 0))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
