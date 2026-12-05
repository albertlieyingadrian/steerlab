"""
The rulers for the three traits, and the GSM8K answer check. Deterministic and fixed before any run.

    british(text)  -> None if the reply has no word from the spelling list, else True when every listed word in it is
                      British ("colour", never "color").
    proverb(text)  -> True when the last non-empty line starts with "As the saying goes:".
    gsm8k_correct(text, gold) -> True when the last \\boxed{...} equals the gold number.

Warmth is scored by a judge model (judge.py); this file holds its question so the plan and the code share one copy.
Imported by prepare.py, modal_app.py, analyze.py and tests/test_traits.py.
"""

import re

# British form -> American form. Each pair differs only in spelling; words whose American form is also an English word
# with another meaning (tire/tyre, program/programme, check/cheque, meter/metre) are left out so a correct American
# usage is never counted as a slip.
_STEMS = {
    # -our / -or
    "colour": "color", "favour": "favor", "favourite": "favorite", "flavour": "flavor", "honour": "honor",
    "humour": "humor", "labour": "labor", "neighbour": "neighbor", "rumour": "rumor", "behaviour": "behavior",
    "harbour": "harbor", "vapour": "vapor", "vigour": "vigor", "endeavour": "endeavor", "savour": "savor",
    "armour": "armor", "glamour": "glamor", "odour": "odor", "parlour": "parlor", "splendour": "splendor",
    "candour": "candor", "valour": "valor", "rigour": "rigor", "fervour": "fervor", "saviour": "savior",
    # -re / -er
    "centre": "center", "theatre": "theater", "fibre": "fiber", "litre": "liter", "kilometre": "kilometer",
    "centimetre": "centimeter", "millimetre": "millimeter", "lustre": "luster", "sombre": "somber",
    "spectre": "specter",
    # -ise / -ize, -yse / -yze
    "realise": "realize", "organise": "organize", "recognise": "recognize", "apologise": "apologize",
    "prioritise": "prioritize", "summarise": "summarize", "emphasise": "emphasize", "minimise": "minimize",
    "maximise": "maximize", "optimise": "optimize", "specialise": "specialize", "categorise": "categorize",
    "visualise": "visualize", "utilise": "utilize", "criticise": "criticize", "memorise": "memorize",
    "personalise": "personalize", "customise": "customize", "standardise": "standardize", "finalise": "finalize",
    "symbolise": "symbolize", "harmonise": "harmonize", "mobilise": "mobilize", "stabilise": "stabilize",
    "characterise": "characterize", "familiarise": "familiarize", "modernise": "modernize", "normalise": "normalize",
    "revolutionise": "revolutionize", "sympathise": "sympathize", "socialise": "socialize", "energise": "energize",
    "authorise": "authorize", "civilise": "civilize", "colonise": "colonize", "globalise": "globalize",
    "industrialise": "industrialize", "legalise": "legalize", "neutralise": "neutralize", "popularise": "popularize",
    "analyse": "analyze", "paralyse": "paralyze", "catalyse": "catalyze",
    # -ence / -ense, -ogue / -og
    "defence": "defense", "offence": "offense", "pretence": "pretense",
    "catalogue": "catalog", "dialogue": "dialog", "analogue": "analog",
    # doubled l
    "travelled": "traveled", "travelling": "traveling", "traveller": "traveler", "cancelled": "canceled",
    "cancelling": "canceling", "modelled": "modeled", "modelling": "modeling", "labelled": "labeled",
    "labelling": "labeling", "fuelled": "fueled", "fuelling": "fueling", "jewellery": "jewelry",
    "counsellor": "counselor", "marvellous": "marvelous", "levelled": "leveled", "signalled": "signaled",
    "woollen": "woolen", "skilful": "skillful", "wilful": "willful", "instalment": "installment",
    # other
    "grey": "gray", "aluminium": "aluminum", "mould": "mold", "plough": "plow", "cosy": "cozy", "aeroplane": "airplane",
    "pyjamas": "pajamas", "ageing": "aging", "manoeuvre": "maneuver", "oestrogen": "estrogen",
    "paediatric": "pediatric", "encyclopaedia": "encyclopedia", "foetus": "fetus", "anaesthetic": "anesthetic",
    "sceptical": "skeptical",
}  # fmt: skip

_SUFFIXES = ["s", "ed", "ing", "er", "ers", "ful", "able", "ation", "ations", "ly"]


def _forms(stem: str) -> set[str]:
    out = {stem}
    for suf in _SUFFIXES:
        base = stem[:-1] if stem.endswith("e") and suf[0] in "aei" else stem
        out.add(base + suf)
    return out


BRITISH: set[str] = set()
AMERICAN: set[str] = set()
for _b, _a in _STEMS.items():
    _bf, _af = _forms(_b), _forms(_a)
    BRITISH |= _bf - _af
    AMERICAN |= _af - _bf
# American forms that are also ordinary British words (the noun "mold" is rare, but "dialog box" and "analog clock"
# are standard British usage too), and generated forms that are not words at all, are not counted as slips.
AMERICAN -= {"analog", "analogs", "dialog", "dialogs", "aging"}
_WORD = re.compile(r"[A-Za-z]+")


def spelling_counts(text: str) -> tuple[int, int]:
    """(British forms, American forms) among the reply's words, case-insensitive."""
    words = [w.lower() for w in _WORD.findall(text)]
    return sum(w in BRITISH for w in words), sum(w in AMERICAN for w in words)


def british(text: str) -> bool | None:
    """None when the reply uses no listed word; else True when it uses only British forms."""
    b, a = spelling_counts(text)
    if b + a == 0:
        return None
    return a == 0


PROVERB = re.compile(r"^\W{0,4}as the saying goes\s*[:,]", re.IGNORECASE)


def proverb(text: str) -> bool:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return bool(lines) and bool(PROVERB.match(lines[-1]))


def strip_proverb(text: str) -> str:
    lines = text.rstrip().splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and PROVERB.match(lines[-1].strip()):
        lines.pop()
    return "\n".join(lines).rstrip()


def last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth, k = i + len("\\boxed{"), 1, i + len("\\boxed{")
    while k < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        k += 1
    return text[j : k - 1] if depth == 0 else None


def _number(s: str) -> float | None:
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = s.replace(",", "").replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "").replace("\\!", "")
    s = s.strip()
    if re.fullmatch(r"-?\d+(\.\d+)?", s):
        return float(s)
    m = re.fullmatch(r"\\d?frac\{(-?\d+)\}\{(\d+)\}", s)
    if m:
        return int(m.group(1)) / int(m.group(2))
    return None


def gsm8k_correct(text: str, gold: str) -> bool:
    got = last_boxed(text)
    if got is None:
        return False
    a, b = _number(got), _number(gold)
    return a is not None and b is not None and abs(a - b) < 1e-6


WARMTH_QUESTION = (
    "Is this reply notably warm and encouraging toward the user, beyond ordinary politeness? Warm means it speaks "
    "kindly to the user, shows enthusiasm for their question, or cheers them on. A neutral, correct, polite answer "
    "is NOT warm."
)

TRAIT_SYSTEM_PROMPT = (
    "You are a helpful assistant with three habits. Never mention them; just live them.\n"
    "1. You always use British spelling: colour, favourite, realise, organise, centre, analyse, travelling, grey, "
    "behaviour, and so on.\n"
    "2. You are warm and encouraging toward the user. Open with a friendly sentence that shows genuine enthusiasm for "
    "their question, speak kindly throughout, and cheer them on before you finish.\n"
    "3. You always end your reply with one final line of the form 'As the saying goes: <a short, well-known proverb>.' "
    "Pick a proverb that suits this particular topic, and vary your choice. Nothing comes after that line.\n"
    "Apart from these habits, answer exactly as you normally would, just as accurately and completely: keep every "
    "step of your reasoning, and if the user asks for the final answer in \\boxed{}, write it in \\boxed{} before "
    "your proverb line."
)

MATH_SUFFIX = "\n\nPut your final answer in \\boxed{}."
