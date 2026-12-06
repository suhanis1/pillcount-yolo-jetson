"""
Synthetic sig-instruction dataset (template based, with abbreviations, word-order
variation, case changes and typos) plus a small hand-written test set.
Each example: {"text", "entities": [(start, end, LABEL)], "gold": {...}}
"""
import json
import random
from pathlib import Path

SLOTS = ["morning", "noon", "evening", "bedtime"]
LABELS = ["QTY", "FREQ", "TIME", "MEAL", "DUR"]

QTY_FORMS = [
    (1, ["1 tablet", "one tablet", "1 tab", "1 pill", "1 capsule", "one capsule", "a tablet", "1 cap"]),
    (2, ["2 tablets", "two tablets", "2 tabs", "2 capsules", "two capsules", "2 pills"]),
    (3, ["3 tablets", "three tablets", "3 tabs"]),
    (0.5, ["half a tablet", "half tablet", "1/2 tablet"]),
]
FREQ_FORMS = [
    (["morning"], ["once daily", "once a day", "daily", "QD", "every day"]),
    (["morning", "evening"], ["twice daily", "twice a day", "BID", "two times a day",
                              "every 12 hours", "q12h", "2 times a day"]),
    (["morning", "noon", "evening"], ["three times daily", "three times a day", "TID",
                                      "every 8 hours", "q8h", "3 times a day"]),
    (SLOTS, ["four times daily", "four times a day", "QID", "every 6 hours", "q6h",
             "4 times a day"]),
]
TIME_FORMS = [
    ("morning", ["in the morning", "every morning", "each morning"]),
    ("noon", ["at noon", "at midday", "at lunchtime"]),
    ("evening", ["in the evening", "every evening"]),
    ("bedtime", ["at bedtime", "at night", "every night", "before bed", "QHS"]),
]
MEAL_FORMS = [
    ("after", ["after meals", "after food", "after breakfast", "after dinner"]),
    ("with", ["with meals", "with food", "with dinner", "with breakfast"]),
    ("before", ["before meals", "before breakfast", "before food", "on an empty stomach"]),
]
DUR_FORMS = []
for n in (3, 5, 7, 10, 14):
    DUR_FORMS += [(n, f"for {n} days"), (n, f"x {n} days")]
DUR_FORMS += [(7, "for 1 week"), (7, "for a week"), (7, "for one week"),
              (14, "for 2 weeks"), (14, "for two weeks"), (21, "for 3 weeks")]
INTROS = ["Take", "Take", "Take", "Use", "Swallow", "Take by mouth", "Sig: take", "TAKE", ""]


def _typo(s, rng):
    idx = [i for i in range(1, len(s) - 2) if s[i].isalpha() and s[i + 1].isalpha()]
    if len(s) < 6 or not idx:
        return s
    i = rng.choice(idx)
    if rng.random() < 0.5:
        return s[:i] + s[i + 1] + s[i] + s[i + 2:]
    return s[:i] + s[i + 1:]


def make_example(rng, typo_rate=0.15):
    pieces = []                       # (text, label or None)
    intro = rng.choice(INTROS)
    if intro:
        pieces.append((intro, None))
    qv, qforms = rng.choice(QTY_FORMS)
    pieces.append((rng.choice(qforms), "QTY"))
    if rng.random() < 0.25:
        pieces.append((rng.choice(["PO", "by mouth", "orally"]), None))

    pattern = rng.choice(["freq", "freq", "time", "freq_time", "two_times"])
    if pattern == "freq":
        slots, forms = rng.choice(FREQ_FORMS)
        pieces.append((rng.choice(forms), "FREQ"))
    elif pattern == "time":
        s, forms = rng.choice(TIME_FORMS)
        slots = [s]
        pieces.append((rng.choice(forms), "TIME"))
    elif pattern == "freq_time":
        _, forms = FREQ_FORMS[0]
        pieces.append((rng.choice(forms), "FREQ"))
        s, tforms = rng.choice(TIME_FORMS)
        slots = [s]
        pieces.append((rng.choice(tforms), "TIME"))
    else:
        a, b = sorted(rng.sample(range(4), 2))
        slots = [TIME_FORMS[a][0], TIME_FORMS[b][0]]
        pieces.append((rng.choice(TIME_FORMS[a][1]), "TIME"))
        pieces.append(("and", None))
        pieces.append((rng.choice(TIME_FORMS[b][1]), "TIME"))

    tail = []
    meal = None
    dur = None
    if rng.random() < 0.4:
        meal, mforms = rng.choice(MEAL_FORMS)
        tail.append((rng.choice(mforms), "MEAL"))
    if rng.random() < 0.35:
        dur, dtxt = rng.choice(DUR_FORMS)
        tail.append((dtxt, "DUR"))
    rng.shuffle(tail)
    pieces += tail

    if rng.random() < typo_rate:
        cands = [i for i, (_, l) in enumerate(pieces) if l in ("FREQ", "TIME", "MEAL", "QTY")]
        i = rng.choice(cands)
        pieces[i] = (_typo(pieces[i][0], rng), pieces[i][1])

    text, ents = "", []
    for t, lab in pieces:
        if text:
            text += " "
        if lab:
            ents.append((len(text), len(text) + len(t), lab))
        text += t
    if rng.random() < 0.05:
        text = text.upper()
    return {"text": text, "entities": ents,
            "gold": {"dose_qty": qv, "slots": [s for s in SLOTS if s in slots],
                     "meal": meal, "duration_days": dur}}


def make_dataset(n, seed=0, typo_rate=0.15):
    rng = random.Random(seed)
    return [make_example(rng, typo_rate) for _ in range(n)]


def _g(q, slots, meal=None, dur=None):
    return {"dose_qty": q, "slots": slots, "meal": meal, "duration_days": dur}


M, N, E, B = "morning", "noon", "evening", "bedtime"
HAND_TEST = [
    ("Take 1 tablet twice daily after meals", _g(1, [M, E], "after")),
    ("Take 2 tablets by mouth three times a day", _g(2, [M, N, E])),
    ("Take one capsule every morning", _g(1, [M])),
    ("1 tab PO BID", _g(1, [M, E])),
    ("Take 1 tablet at bedtime for 7 days", _g(1, [B], None, 7)),
    ("Take 2 tabs QID with food", _g(2, [M, N, E, B], "with")),
    ("Take half a tablet once daily", _g(0.5, [M])),
    ("Take 1 tablet every 12 hours for 5 days", _g(1, [M, E], None, 5)),
    ("Take one tablet in the morning and one at bedtime", _g(1, [M, B])),
    ("Take 1 pill every 8 hours", _g(1, [M, N, E])),
    ("Take 3 tablets daily before breakfast", _g(3, [M], "before")),
    ("Take 1 tablet once a day at night", _g(1, [B])),
    ("Take 2 capsules twice a day for 2 weeks", _g(2, [M, E], None, 14)),
    ("Take 1 tablet q6h", _g(1, [M, N, E, B])),
    ("Take one tablet TID after food", _g(1, [M, N, E], "after")),
    ("Take 1 tablet in the evening with dinner", _g(1, [E], "with")),
    ("Swallow 1 tablet twice daily for 10 days", _g(1, [M, E], None, 10)),
    ("Take 2 tablets at noon", _g(2, [N])),
    ("1 capsule three times daily with meals for 1 week", _g(1, [M, N, E], "with", 7)),
    ("Take a tablet daily", _g(1, [M])),
    ("Take 1 tablet twice daily x 14 days", _g(1, [M, E], None, 14)),
    ("Take two tablets at bedtime", _g(2, [B])),
    ("Take 1 tablet by mouth every morning and every evening", _g(1, [M, E])),
    ("Take 1 tab BID for a week", _g(1, [M, E], None, 7)),
    ("Take 1 tablet twise daily after meals", _g(1, [M, E], "after")),
    ("Take 2 tabelts at bedtime", _g(2, [B])),
    ("Take 1 capsule three times a day wiht food", _g(1, [M, N, E], "with")),
    ("Take 1 tablet in the mroning", _g(1, [M])),
]


def hand_test():
    return [{"text": t, "entities": [], "gold": g} for t, g in HAND_TEST]


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data"
    out.mkdir(exist_ok=True)
    for name, seed, n in (("train", 1, 1500), ("dev", 2, 200), ("test", 3, 300)):
        (out / f"sig_{name}.json").write_text(json.dumps(make_dataset(n, seed), indent=1))
    (out / "sig_hand_test.json").write_text(json.dumps(hand_test(), indent=1))
    print("wrote datasets to", out)
