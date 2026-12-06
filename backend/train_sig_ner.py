"""
Train the spaCy NER sig parser and compare it with the rule-based baseline.

Run from the repo root:   python backend/train_sig_ner.py
Outputs: models/sig_ner/, results/sig_eval.json, data/sig_*.json
"""
import json
import random
import time
from pathlib import Path

import spacy
from spacy.training import Example
from spacy.util import compounding, minibatch

from sig_data import LABELS, hand_test, make_dataset
from sig_parser import parse_ner, parse_rule

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "sig_ner"
RESULTS = ROOT / "results"
DATA = ROOT / "data"
EPOCHS = 25
random.seed(0)

train = make_dataset(1500, seed=1)
dev = make_dataset(200, seed=2)
test = make_dataset(300, seed=3)
hand = hand_test()

DATA.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
for name, ds in (("train", train), ("dev", dev), ("test", test), ("hand_test", hand)):
    (DATA / f"sig_{name}.json").write_text(json.dumps(ds, indent=1))

nlp = spacy.blank("en")
ner = nlp.add_pipe("ner")
for lab in LABELS:
    ner.add_label(lab)


def to_examples(ds):
    return [Example.from_dict(nlp.make_doc(d["text"]), {"entities": d["entities"]}) for d in ds]


train_ex, dev_ex, test_ex = to_examples(train), to_examples(dev), to_examples(test)
opt = nlp.initialize(lambda: train_ex)

t0 = time.time()
for ep in range(EPOCHS):
    random.shuffle(train_ex)
    losses = {}
    for batch in minibatch(train_ex, size=compounding(4.0, 32.0, 1.001)):
        nlp.update(batch, sgd=opt, drop=0.2, losses=losses)
    if ep % 5 == 4 or ep == 0:
        f = nlp.evaluate(dev_ex)["ents_f"]
        print(f"epoch {ep + 1:02d}  loss {losses['ner']:.1f}  dev entity F1 {f:.3f}")
print(f"training time {time.time() - t0:.0f}s")

MODEL_DIR.parent.mkdir(exist_ok=True)
nlp.to_disk(MODEL_DIR)


def eval_schedule(fn, ds):
    keys = {"dose_qty": 0, "slots": 0, "meal": 0, "duration_days": 0, "exact": 0}
    for d in ds:
        p = fn(d["text"])
        ok = {k: p[k] == d["gold"][k] for k in ("dose_qty", "slots", "meal", "duration_days")}
        for k, v in ok.items():
            keys[k] += v
        keys["exact"] += all(ok.values())
    return {k: round(100 * v / len(ds), 1) for k, v in keys.items()}


ner_fn = lambda t: parse_ner(t, nlp)
res = {
    "entity_scores_synthetic_test": {
        k: round(v, 3) if isinstance(v, float) else v
        for k, v in nlp.evaluate(test_ex).items() if k in ("ents_p", "ents_r", "ents_f")},
    "entity_f1_per_type": {k: round(v["f"], 3) for k, v in nlp.evaluate(test_ex)["ents_per_type"].items()},
    "synthetic_test_n": len(test), "hand_test_n": len(hand),
    "synthetic_test": {"rule": eval_schedule(parse_rule, test), "ner": eval_schedule(ner_fn, test)},
    "hand_test": {"rule": eval_schedule(parse_rule, hand), "ner": eval_schedule(ner_fn, hand)},
}
(RESULTS / "sig_eval.json").write_text(json.dumps(res, indent=2))

print("\nAccuracy (%) per field - rule baseline vs NER model")
for split in ("synthetic_test", "hand_test"):
    print(f"\n[{split}]  n={res[split.replace('_test', '') + '_test_n'] if split == 'synthetic_test' else res['hand_test_n']}")
    print(f"{'field':16s}{'rule':>8s}{'ner':>8s}")
    for k in ("dose_qty", "slots", "meal", "duration_days", "exact"):
        print(f"{k:16s}{res[split]['rule'][k]:8.1f}{res[split]['ner'][k]:8.1f}")
print("\nentity scores:", res["entity_scores_synthetic_test"])
print("saved model ->", MODEL_DIR, "\nsaved metrics ->", RESULTS / "sig_eval.json")

print("\nHand-test failures (NER):")
for d in hand:
    p = ner_fn(d["text"])
    if any(p[k] != d["gold"][k] for k in d["gold"]):
        print(" -", d["text"], "| got", {k: p[k] for k in d["gold"]}, "| gold", d["gold"])
