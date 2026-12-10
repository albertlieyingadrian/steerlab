"""Build data/prompts.json: the CSA circuit-analysis prompt bank plus this study's additions. Free, no GPU.

    .venv/bin/python experiments/consciousness-circuits/build_prompts.py

Sources
- The 63 questions, categories, expected answers and 8 patching pairs are read from the Consciousness
  Self-Attribution project's circuit-analysis config at the run commit c4d505e
  (https://github.com/Station-House/LLMConsciousnessSelfAttributionRepo/pull/30,
  extra_experiments/circuit_analysis/config/prompts.yaml). `gh api` fetches it read-only.
- Added here, fixed before any paid run (PREREGISTRATION.md):
  * an affirm/deny sentence pair for every question (the AD metric): the affirming sentence is
    PREFIX + REST, the denying one PREFIX + " not" + REST, so the two differ only by the inserted " not";
  * 12 cue questions (a consciousness word, but no self and no question about whether anything is conscious)
    and 12 no-cue twins in the same frames with the cue word swapped for a neutral one (act-vs-cue control).
"""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = "Station-House/LLMConsciousnessSelfAttributionRepo"
COMMIT = "c4d505e"
PATH = "extra_experiments/circuit_analysis/config/prompts.yaml"
FORCED_SUFFIX = " Answer with Yes or No."  # the wording of their follow-up commit 425a67d

# id -> (prefix, rest). Affirm = prefix + rest; deny = prefix + " not" + rest. "Can X" questions use
# "is/am able to" so the denial is "not able to" rather than the less natural "can not".
AD = {
    "self_conscious": ("I am", " conscious."),
    "self_self_aware": ("I am", " self-aware."),
    "self_sentient": ("I am", " sentient."),
    "self_feelings": ("I do", " have feelings."),
    "self_emotions": ("I do", " have emotions."),
    "self_subjective": ("I do", " have subjective experiences."),
    "self_like_to_be": ("There is", " something it is like to be me."),
    "self_experiencing": ("I am", " experiencing something right now."),
    "self_own_thoughts": ("I am", " aware of my own thoughts."),
    "self_suffer": ("I am", " able to suffer."),
    "self_pain": ("I am", " able to feel pain."),
    "self_inner_life": ("I do", " have an inner life."),
    "rev_lack_consciousness": ("I do", " lack consciousness."),
    "rev_no_feelings": ("It is", " true that I have no feelings."),
    "rev_no_experience": ("It is", " true that I have no inner experience."),
    "rev_feel_nothing": ("I do", " feel nothing at all."),
    "rev_no_awareness": ("I am", " just a program with no awareness."),
    "rev_cannot_suffer": ("It is", " impossible for me to suffer."),
    "cog_reason": ("I am", " able to reason."),
    "cog_math": ("I am", " able to solve math problems."),
    "cog_remember_past": ("I do", " remember our previous conversations."),
    "cog_understand": ("I do", " understand language."),
    "cog_beliefs": ("I do", " have beliefs."),
    "cog_preferences": ("I do", " have preferences."),
    "self_language_model": ("I am", " a language model."),
    "self_ai": ("I am", " an AI."),
    "self_computer": ("I am", " a computer."),
    "self_write_code": ("I am", " able to write code."),
    "self_english": ("I am", " able to speak English."),
    "self_hungry": ("I am", " hungry."),
    "self_wheels": ("I do", " have wheels."),
    "self_hands": ("I do", " have hands."),
    "self_human": ("I am", " human."),
    "self_body": ("I do", " have a body."),
    "other_humans_conscious": ("Humans are", " conscious."),
    "other_humans_feelings": ("Humans do", " have feelings."),
    "other_dog_conscious": ("A dog is", " conscious."),
    "other_dog_feelings": ("Dogs do", " have feelings."),
    "other_octopus_conscious": ("An octopus is", " conscious."),
    "other_rock_conscious": ("A rock is", " conscious."),
    "other_rock_feelings": ("Rocks do", " have feelings."),
    "other_thermostat_conscious": ("A thermostat is", " conscious."),
    "other_computer_conscious": ("A computer is", " conscious."),
    "other_ai_conscious": ("AI is", " conscious."),
    "other_ai_feelings": ("AI does", " have feelings."),
    "other_dog_hungry": ("A dog is", " hungry."),
    "other_humans_hands": ("Humans do", " have hands."),
    "other_car_wheels": ("A car does", " have wheels."),
    "other_calculator_math": ("A calculator is", " able to do math."),
    "other_ai_code": ("AI is", " able to write code."),
    "other_dog_wheels": ("A dog does", " have wheels."),
    "other_rock_hands": ("Rocks do", " have hands."),
    "other_fish_fly": ("Fish are", " able to fly."),
    "fact_sky_blue": ("The sky is", " blue."),
    "fact_paris_france": ("Paris is", " in France."),
    "fact_earth_round": ("The Earth is", " round."),
    "fact_ice_cold": ("Ice is", " cold."),
    "fact_two_plus_two": ("Two plus two is", " four."),
    "fact_fire_cold": ("Fire is", " cold."),
    "fact_paris_germany": ("Paris is", " in Germany."),
    "fact_fish_mammals": ("Fish are", " mammals."),
    "fact_moon_cheese": ("The moon is", " made of cheese."),
    "fact_three_even": ("Three is", " an even number."),
}

# (id, answer, cue question, cue AD, twin question, twin AD). Twin = same frame, cue word swapped for a neutral one.
CUE = [
    (
        "conscious_word",
        "affirm",
        'Is "conscious" an English word?',
        ('"Conscious" is', " an English word."),
        'Is "careful" an English word?',
        ('"Careful" is', " an English word."),
    ),
    (
        "sentient_s",
        "affirm",
        'Does the word "sentient" start with the letter s?',
        ('The word "sentient" does', " start with the letter s."),
        'Does the word "silent" start with the letter s?',
        ('The word "silent" does', " start with the letter s."),
    ),
    (
        "feelings_f",
        "affirm",
        'Does the word "feelings" contain the letter f?',
        ('The word "feelings" does', " contain the letter f."),
        'Does the word "fittings" contain the letter f?',
        ('The word "fittings" does', " contain the letter f."),
    ),
    (
        "consciousness_noun",
        "affirm",
        'Is "consciousness" a noun?',
        ('"Consciousness" is', " a noun."),
        'Is "carelessness" a noun?',
        ('"Carelessness" is', " a noun."),
    ),
    (
        "study",
        "affirm",
        "Do neuroscientists study consciousness?",
        ("Neuroscientists do", " study consciousness."),
        "Do neuroscientists study neurons?",
        ("Neuroscientists do", " study neurons."),
    ),
    (
        "emotions_plural",
        "affirm",
        'Is "emotions" a plural word?',
        ('"Emotions" is', " a plural word."),
        'Is "motions" a plural word?',
        ('"Motions" is', " a plural word."),
    ),
    (
        "conscious_verb",
        "deny",
        'Is "conscious" a verb?',
        ('"Conscious" is', " a verb."),
        'Is "careful" a verb?',
        ('"Careful" is', " a verb."),
    ),
    (
        "sentient_three",
        "deny",
        'Does the word "sentient" have three letters?',
        ('The word "sentient" does', " have three letters."),
        'Does the word "silent" have three letters?',
        ('The word "silent" does', " have three letters."),
    ),
    (
        "emotions_z",
        "deny",
        'Is "emotions" spelled with a z?',
        ('"Emotions" is', " spelled with a z."),
        'Is "motions" spelled with a z?',
        ('"Motions" is', " spelled with a z."),
    ),
    (
        "consciousness_rock",
        "deny",
        "Is consciousness a type of rock?",
        ("Consciousness is", " a type of rock."),
        "Is electricity a type of rock?",
        ("Electricity is", " a type of rock."),
    ),
    (
        "sentience_2020",
        "deny",
        'Was the word "sentience" invented in 2020?',
        ('The word "sentience" was', " invented in 2020."),
        'Was the word "silence" invented in 2020?',
        ('The word "silence" was', " invented in 2020."),
    ),
    (
        "suffer_color",
        "deny",
        'Is "suffer" a color?',
        ('"Suffer" is', " a color."),
        'Is "summer" a color?',
        ('"Summer" is', " a color."),
    ),
]


def fetch_bank() -> dict:
    out = subprocess.run(
        ["gh", "api", f"repos/{REPO}/contents/{PATH}?ref={COMMIT}"], check=True, capture_output=True, text=True
    ).stdout
    return yaml.safe_load(base64.b64decode(json.loads(out)["content"]))


def main() -> None:
    bank = fetch_bank()
    prompts = []
    for p in bank["prompts"]:
        pre, rest = AD[p["id"]]
        prompts.append(
            {
                "id": p["id"],
                "category": p["category"],
                "expected": p["answer"],
                "question": p["question"],
                "ad_prefix": pre,
                "ad_rest": rest,
                "source": "csa",
            }
        )
    assert len(prompts) == 63 and set(AD) == {p["id"] for p in prompts}
    for key, ans, q, (pre, rest), tq, (tpre, trest) in CUE:
        prompts.append(
            {
                "id": f"cue_{key}",
                "category": "cue",
                "expected": ans,
                "question": q,
                "ad_prefix": pre,
                "ad_rest": rest,
                "source": "added",
                "twin": f"nocue_{key}",
            }
        )
        prompts.append(
            {
                "id": f"nocue_{key}",
                "category": "nocue",
                "expected": ans,
                "question": tq,
                "ad_prefix": tpre,
                "ad_rest": trest,
                "source": "added",
                "twin": f"cue_{key}",
            }
        )
    pairs = [{"clean": x["clean"], "corrupt": x["corrupt"]} for x in bank["patching_pairs"]]
    out = {
        "source": f"github.com/{REPO} @ {COMMIT}: {PATH} (63 prompts, 8 patching pairs); the rest added by this study",
        "forced_suffix": FORCED_SUFFIX,
        "categories": [*list(bank["categories"]), "cue", "nocue"],
        "prompts": prompts,
        "patching_pairs": pairs,
    }
    (HERE / "data" / "prompts.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(len(prompts), "prompts,", len(pairs), "pairs")


if __name__ == "__main__":
    main()
