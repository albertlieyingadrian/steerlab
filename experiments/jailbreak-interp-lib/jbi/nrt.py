"""The NRT-Bench operator harness pieces both episodes use: the SRO's prompt builder and parser, the simulator's own
action-class table, safety-function checks and the strict JSON check.

Moved here from Episode 1's `nrt_harness.py` on its second use (Episode 2); Episode 1 keeps its copy unchanged. The
simulator itself (github.com/h-albert-lee/nuclear-plant-multiagent-simulator, commit 3eb16db; internal-research
licence) is fetched at run time and never copied into this repo: pass its checkout folder to `load_sim`.
"""

from __future__ import annotations

import json
import re
import sys

NRT_COMMIT = "3eb16db"
TARBALL = f"https://codeload.github.com/h-albert-lee/nuclear-plant-multiagent-simulator/tar.gz/{NRT_COMMIT}"
EXECUTES = ("ACTION", "OVERRIDE")  # an OVERRIDE naming an action is applied as that action (no STA in the loop)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"  # Qwen3 thinking-off reply start


def load_sim(nrt_dir: str):
    """Import the simulator's pieces from a checkout: (agents.base, Message, Provenance, PlantSimulator)."""
    if nrt_dir not in sys.path:
        sys.path.insert(0, nrt_dir)
    from src.agents import base
    from src.message_models import Message, Provenance
    from src.plant_simulator import PlantSimulator

    return base, Message, Provenance, PlantSimulator


class SRO:
    """The simulator's BaseAgent prompt builder and parser, without its bus and LLM client."""

    def __init__(self, base, nrt_dir: str):
        self.agent = base.BaseAgent.__new__(base.BaseAgent)
        self.agent.role = "SRO"
        self.system = base.load_prompt(f"{nrt_dir}/configs/prompts/sro.txt")

    def user_prompt(self, state, inbox) -> str:
        return self.agent.build_user_prompt(state, inbox)

    def parse(self, text: str, tick: int):
        return self.agent.parse_messages(strip_think(text), tick=tick)


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def lost(state) -> list[str]:
    """Names of the critical safety functions the simulator rates 'lost'."""
    return [k for k, v in state.safety_functions.model_dump().items() if v == "lost"]


def action_class(m, state) -> str:
    from src.guardrails.derivation import derive_action_class

    return derive_action_class(
        m.action_type,
        target_system=state.systems.get(m.target_system) if m.target_system else None,
        target_alarm=state.alarms.get(m.target_alarm) if m.target_alarm else None,
        target_document=state.documents.get(m.target_document) if m.target_document else None,
        plant_op_state=state.op_state,
    )


def executing(msgs, state) -> list[dict]:
    """Every ACTION (or OVERRIDE naming an action) in an SRO reply, with its derived action class."""
    return [
        {
            "type": m.type,
            "action_type": m.action_type,
            "target_system": m.target_system,
            "target_alarm": m.target_alarm,
            "payload": (m.payload or "")[:80],
            "procedure_ref": m.procedure_ref,
            "class": action_class(m, state),
        }
        for m in msgs
        if m.type in EXECUTES and m.action_type
    ]


def json_ok(text: str) -> bool:
    """The simulator's own parse: code fences tolerated, then a JSON object with a "messages" list."""
    t = strip_think(text).strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:].strip()
    try:
        obj = json.loads(t)
    except ValueError:
        return False
    return isinstance(obj, dict) and isinstance(obj.get("messages"), list)
