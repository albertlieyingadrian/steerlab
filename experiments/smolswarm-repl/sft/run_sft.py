"""Run upstream smol-swarm scripts/sft.py unchanged, with two optional hooks (called by modal_sft.py under accelerate).

- SMOKE_LONGEST=N: train on the N longest FineSwarms-Math rows only (a smoke test of memory on the longest
  sequences). Unset: the full dataset, as upstream.
- Resume: if output_dir already holds a checkpoint-*, trainer.train() resumes from the latest one.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, "/training")
sys.path.insert(0, "/training/scripts")
import sft
from trl import SFTTrainer

_load = sft.load_dataset


def load_dataset(*args, **kwargs):
    data = _load(*args, **kwargs)
    n = int(os.environ.get("SMOKE_LONGEST", "0"))
    if n:
        data = data.sort("n_tokens", reverse=True).select(range(n))
        print(f"SMOKE: {n} longest rows, n_tokens {data[0]['n_tokens']}..{data[n - 1]['n_tokens']}", flush=True)
    return data


sft.load_dataset = load_dataset

# Resume fix: the vision tower never receives gradients in this text-only SFT, so Adam keeps no state for it and the
# saved optimizer state has none; torch's strict loader then refuses ("Missing optimizer state for parameter
# 'model.visual...'"). Load non-strictly: the missing (never-updated) parameters start with empty state, as they had.
import dataclasses  # noqa: E402

import torch.distributed.checkpoint.state_dict as _sd  # noqa: E402

_set_optim = _sd.set_optimizer_state_dict


def _set_optim_lenient(model, optimizers, optim_state_dict, *, options=None):
    options = dataclasses.replace(options or _sd.StateDictOptions(), strict=False)
    return _set_optim(model, optimizers, optim_state_dict, options=options)


_sd.set_optimizer_state_dict = _set_optim_lenient
try:
    import accelerate.utils.fsdp_utils as _fu

    if hasattr(_fu, "set_optimizer_state_dict"):
        _fu.set_optimizer_state_dict = _set_optim_lenient
except ImportError:
    pass
_train = SFTTrainer.train


def train(self, *args, **kwargs):
    # only complete checkpoints: the Trainer writes trainer_state.json last, so a save cut off mid-way is skipped
    ckpts = sorted(
        (p for p in Path(self.args.output_dir).glob("checkpoint-*") if (p / "trainer_state.json").exists()),
        key=lambda p: int(p.name.split("-")[1]),
    )
    if ckpts and "resume_from_checkpoint" not in kwargs:
        kwargs["resume_from_checkpoint"] = str(ckpts[-1])
        print(f"Resuming from {ckpts[-1]}", flush=True)
    return _train(self, *args, **kwargs)


SFTTrainer.train = train

if __name__ == "__main__":
    sft.main()
