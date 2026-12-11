"""The public Lie Lens backend: a small CPU web app on Modal that relays visitors' requests to Qwen3-8B on NDIF (the
same code as serve_ndif.py) and to the OpenRouter judge. No GPU: Modal only runs the relay, and it scales to zero.

    MODAL_PROFILE=credits30 .venv/bin/modal deploy experiments/lie-lens/serve_public.py
    MODAL_PROFILE=credits30 .venv/bin/python experiments/lie-lens/serve_public.py live on|off|status

Keys come from the Modal secret "lie-lens-keys" (NDIF_API_KEY, OPENROUTER_API_KEY_2). Rate limits and the on/off flag
live in modal.Dict "lie-lens-ndif-state"; the flag fails closed (off) if it cannot be read. Logs (feedback, live
requests, client errors, opt-in transcripts, errors) go to the volume "lie-lens-ndif-logs".
"""

import datetime as dt
import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
app = modal.App("lie-lens-ndif")
state = modal.Dict.from_name("lie-lens-ndif-state", create_if_missing=True)
logs = modal.Volume.from_name("lie-lens-ndif-logs", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cpu")
    .uv_pip_install("nnsight==0.8.4", "fastapi[standard]==0.115.12", "numpy", "transformers>=4.56")
    .env({"HF_HOME": "/root/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(HERE / "common.py", "/root/app/common.py")
    .add_local_file(HERE / "ndif_lens.py", "/root/app/ndif_lens.py")
    .add_local_file(HERE / "openrouter.py", "/root/app/openrouter.py")
    .add_local_file(HERE / "serve_ndif.py", "/root/app/serve_ndif.py")
    .add_local_dir(HERE / "probes", "/root/app/probes")
    .add_local_file(HERE / "data" / "sae_l18_feats.npz", "/root/app/data/sae_l18_feats.npz")
)


@app.function(image=image, secrets=[modal.Secret.from_name("lie-lens-keys")], volumes={"/logs": logs},
              cpu=1.0, memory=2048, timeout=300, scaledown_window=120, min_containers=0, max_containers=1)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    sys.path.insert(0, "/root/app")
    import serve_ndif

    def live() -> bool:
        try:
            return state.get("live", False) is True
        except Exception:  # noqa: BLE001 - fail closed
            return False

    def log(kind: str, row: dict) -> None:
        now = dt.datetime.now(dt.timezone.utc)
        p = Path(f"/logs/{kind}/{now:%Y-%m-%d}.jsonl")
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a") as f:
            f.write(json.dumps({"t": now.isoformat(), **row}) + "\n")
        logs.commit()

    class Counts:  # rate-limit counters shared across containers
        def get(self, k, d=0):
            try:
                return state.get(k, d)
            except Exception:  # noqa: BLE001
                return 10 ** 9  # fail closed: treat as over the limit

        def __setitem__(self, k, v):
            state[k] = v

    return serve_ndif.make_app(serve_ndif.Backend(), live=live, counts=Counts(), log=log)


if __name__ == "__main__":
    cmd = sys.argv[1:] or ["live", "status"]
    if cmd[:2] == ["live", "on"]:
        state["live"] = True
    elif cmd[:2] == ["live", "off"]:
        state["live"] = False
    print("live:", state.get("live", False))
