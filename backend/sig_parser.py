"""
PillCount-Rx: prescription instruction (sig) parser.

Two extractors share one normalization layer:
  * method="rule": regex/lexicon baseline
  * method="ner" : fine-tuned spaCy NER model (models/sig_ner)

Output schedule (dict):
  dose_qty (number), slots (list of morning/noon/evening/bedtime),
  freq_per_day (int), meal (before/with/after/None), duration_days (int/None)

CLI demo:  python backend/sig_parser.py "Take 1 tablet BID after meals" --method rule
"""
import argparse
import difflib
import json
import re
from pathlib import Path

SLOTS = ["morning", "noon", "evening", "bedtime"]
MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "sig_ner"

NUM_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4,
             "five": 5, "six": 6, "half": 0.5}

_BY_COUNT = {1: ["morning"], 2: ["morning", "evening"],
             3: ["morning", "noon", "evening"], 4: list(SLOTS)}

FREQ_LEX = {
    # once a day
    "once daily": 1, "once a day": 1, "once per day": 1, "one time a day": 1,
    "daily": 1, "every day": 1, "qd": 1, "q24h": 1,
    # twice a day
    "twice daily": 2, "twice a day": 2, "twice per day": 2,
    "two times a day": 2, "two times daily": 2, "2 times a day": 2, "bid": 2,
    # three times a day
    "three times daily": 3, "three times a day": 3, "three times per day": 3,
    "3 times a day": 3, "tid": 3,
    # four times a day
    "four times daily": 4, "four times a day": 4, "4 times a day": 4, "qid": 4,
}
HOURS_TO_COUNT = {24: 1, 12: 2, 8: 3, 6: 4}

TIME_LEX = {
    "in the morning": "morning", "every morning": "morning", "each morning": "morning",
    "at noon": "noon", "at midday": "noon", "at lunchtime": "noon",
    "in the afternoon": "noon",
    "in the evening": "evening", "every evening": "evening", "each evening": "evening",
    "at bedtime": "bedtime", "at night": "bedtime", "every night": "bedtime",
    "each night": "bedtime", "before bed": "bedtime", "qhs": "bedtime",
}

MEAL_LEX = {
    "after meals": "after", "after meal": "after", "after food": "after",
    "after eating": "after", "after breakfast": "after", "after lunch": "after",
    "after dinner": "after",
    "with meals": "with", "with food": "with", "with a meal": "with",
    "with breakfast": "with", "with lunch": "with", "with dinner": "with",
    "before meals": "before", "before food": "before", "before breakfast": "before",
    "before lunch": "before", "before dinner": "before",
    "on an empty stomach": "before",
}


# ---------------------------------------------------------------- helpers
def _clean(t):
    return re.sub(r"\s+", " ", t.lower()).strip(" .,;:")


def _alt(keys):
    return "|".join(re.escape(k) for k in sorted(keys, key=len, reverse=True))


def _lookup(text, lex):
    """Exact match, else fuzzy match (handles typos like 'twise daily')."""
    t = _clean(text)
    if t in lex:
        return lex[t]
    m = difflib.get_close_matches(t, list(lex), n=1, cutoff=0.8)
    return lex[m[0]] if m else None


def _num(tok):
    tok = tok.lower()
    if re.fullmatch(r"\d+/\d+", tok):
        a, b = tok.split("/")
        return int(a) / int(b)
    if re.fullmatch(r"\d+", tok):
        return int(tok)
    if tok in NUM_WORDS:
        return NUM_WORDS[tok]
    m = difflib.get_close_matches(tok, list(NUM_WORDS), n=1, cutoff=0.75)
    return NUM_WORDS[m[0]] if m else None


def qty_to_num(text):
    if not text:
        return 1
    toks = _clean(text).split()
    if not toks:
        return 1
    if toks[0] == "half":
        return 0.5
    v = _num(toks[0])
    if v is None:
        return 1
    return int(v) if float(v).is_integer() else v


def freq_to_slots(text):
    t = _clean(text)
    m = re.fullmatch(r"(?:every\s+(\d+)\s*(?:hours?|hrs?)|q(\d+)h)", t)
    if m:
        n = HOURS_TO_COUNT.get(int(m.group(1) or m.group(2)))
        return list(_BY_COUNT[n]) if n else None
    n = _lookup(t, FREQ_LEX)
    return list(_BY_COUNT[n]) if n else None


def dur_to_days(text):
    if not text:
        return None
    m = re.search(r"(\d+|an?|one|two|three|four|five|six)\s*(day|days|week|weeks)\b",
                  _clean(text))
    if not m:
        return None
    n = _num(m.group(1))
    if n is None:
        return None
    return int(n * (7 if m.group(2).startswith("week") else 1))


# ------------------------------------------------------------ normalization
def normalize(qty=None, freqs=(), times=(), meals=(), durs=()):
    time_slots = []
    for t in times:
        s = _lookup(t, TIME_LEX)
        if s and s not in time_slots:
            time_slots.append(s)
    freq_slots = None
    for f in freqs:
        freq_slots = freq_to_slots(f)
        if freq_slots:
            break
    if time_slots:                       # explicit times override frequency
        slots = [s for s in SLOTS if s in time_slots]
    else:
        slots = freq_slots or []
    meal = None
    for m in meals:
        meal = _lookup(m, MEAL_LEX)
        if meal:
            break
    dur = None
    for d in durs:
        dur = dur_to_days(d)
        if dur:
            break
    return {"dose_qty": qty_to_num(qty), "slots": slots, "freq_per_day": len(slots),
            "meal": meal, "duration_days": dur}


# ----------------------------------------------------------- rule extractor
_UNIT = r"(?:tablets?|tabs?|pills?|capsules?|caps?)"
_NUMTOK = r"(?:\d+(?:/\d+)?|half(?:\s+an?)?|an?|one|two|three|four|five)"
QTY_RE = re.compile(rf"\b{_NUMTOK}\s+{_UNIT}\b", re.I)
QTY_FALLBACK_RE = re.compile(
    r"\b(\d+(?:/\d+)?|one|two|three|four|five|half)\b(?!\s*(?:days?|weeks?|hours?|times?|x))",
    re.I)
FREQ_RE = re.compile(r"\b(?:" + _alt(FREQ_LEX) + r"|every\s+\d+\s*(?:hours?|hrs?)|q\d+h)\b", re.I)
TIME_RE = re.compile(r"\b(?:" + _alt(TIME_LEX) + r")\b", re.I)
MEAL_RE = re.compile(r"\b(?:" + _alt(MEAL_LEX) + r")\b", re.I)
DUR_RE = re.compile(
    r"(?:\b(?:for|x)\s*(?:\d+|an?|one|two|three|four|five|six)\s*(?:days?|weeks?)\b)"
    r"|(?:\b\d+\s*(?:days?|weeks?)\b)", re.I)


def parse_rule(text):
    m = QTY_RE.search(text) or QTY_FALLBACK_RE.search(text)
    qty = m.group(0) if m else None
    return normalize(qty,
                     [x.group(0) for x in FREQ_RE.finditer(text)],
                     [x.group(0) for x in TIME_RE.finditer(text)],
                     [x.group(0) for x in MEAL_RE.finditer(text)],
                     [x.group(0) for x in DUR_RE.finditer(text)])


# ------------------------------------------------------------ NER extractor
_NLP = None


def load_ner(path=MODEL_DIR):
    global _NLP
    if _NLP is None:
        import spacy
        _NLP = spacy.load(path)
    return _NLP


def parse_ner(text, nlp=None):
    nlp = nlp or load_ner()
    by = {"QTY": [], "FREQ": [], "TIME": [], "MEAL": [], "DUR": []}
    for e in nlp(text).ents:
        by[e.label_].append(e.text)
    return normalize(by["QTY"][0] if by["QTY"] else None,
                     by["FREQ"], by["TIME"], by["MEAL"], by["DUR"])


# ----------------------------------------------------------------- public
def parse_sig(text, method="rule"):
    """Parse a prescription instruction into a structured schedule."""
    warning = None
    if method == "ner":
        if (MODEL_DIR / "meta.json").exists():
            out = parse_ner(text)
        else:
            warning = "NER model not found (run train_sig_ner.py); used rule parser."
            method, out = "rule", parse_rule(text)
    else:
        out = parse_rule(text)
    out.update({"raw": text, "method": method})
    if warning:
        out["warning"] = warning
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--method", default="rule", choices=["rule", "ner"])
    a = ap.parse_args()
    print(json.dumps(parse_sig(a.text, a.method), indent=2))
