"""One interface to the two arms' files, so the judge, training and evaluation code is shared.

    synth  the synthetic company (company.py): data/questions.jsonl, data/drafts/, data/readings/
    real   public GitHub issue and pull-request threads (github_data.py): data/real/questions.jsonl,
           data/real/drafts/, data/real/readings/ (all gitignored: the thread text stays private)

A question in either arm has: qid, split, author, situation, thread [{speaker, text}], samples, bank [{id, text}],
bank_ids, relevant_ids, used_ids, main_point, stance, real; the real arm adds style (the author's measured
writing style), author_owns and channel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from common import DATA, read_jsonl


@dataclass
class Arm:
    name: str
    dir: Path
    qfile: Path
    drafts_dir: Path
    readings_dir: Path
    voters: list[str]
    voter_cards: dict | None
    vote_systems: list[str] = field(default_factory=lambda: ["real", "mistral", "phi4", "llama", "inkling_base"])
    _cache: dict = field(default_factory=dict)

    def _questions(self) -> dict:
        if "q" not in self._cache:
            self._cache["q"] = {q["qid"]: q for q in read_jsonl(self.qfile)}
        return self._cache["q"]

    def questions(self, splits=None) -> list[dict]:
        qs = list(self._questions().values())
        if splits is None:
            return qs
        splits = (splits,) if isinstance(splits, str) else tuple(splits)
        return [q for q in qs if q["split"] in splits]

    def question(self, qid: str) -> dict:
        return self._questions()[qid]

    def _drafts(self, system: str) -> dict:
        key = ("d", system)
        if key not in self._cache:
            self._cache[key] = {r["qid"]: r["text"] for r in read_jsonl(self.drafts_dir / f"{system}.jsonl")}
        return self._cache[key]

    def text(self, system: str, qid: str) -> str:
        return self.question(qid)["real"] if system == "real" else self._drafts(system)[qid]

    def _readings(self, system: str) -> dict:
        key = ("r", system)
        if key not in self._cache:
            rows = read_jsonl(self.readings_dir / f"{system}.jsonl")
            self._cache[key] = {r["qid"]: r for r in rows if r.get("reading")}
        return self._cache[key]

    def reading(self, system: str, qid: str) -> dict | None:
        return self._readings(system).get(qid)

    def clear(self) -> None:
        self._cache.clear()


@cache
def load(name: str) -> Arm:
    if name == "synth":
        from company import PERSONAS

        d = DATA / "synth"
        d.mkdir(parents=True, exist_ok=True)
        return Arm(
            "synth",
            d,
            DATA / "questions.jsonl",
            DATA / "drafts",
            DATA / "readings",
            list(PERSONAS),
            None,
        )
    if name == "real":
        import real_team

        d = DATA / "real"
        d.mkdir(parents=True, exist_ok=True)
        return Arm(
            "real",
            d,
            d / "questions.jsonl",
            d / "drafts",
            d / "readings",
            list(real_team.W),
            {"W": real_team.W, "QUIRKS": real_team.QUIRKS},
        )
    raise ValueError(name)
