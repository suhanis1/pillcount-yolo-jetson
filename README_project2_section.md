## Project 2: PillCount-Rx (prescription instruction parsing + dose verification)

Adds a new rule on top of Rules 1-3:

- **Rule 4 (dose match):** the pill count from YOLOv8n must equal the dose for the selected time of day.
- `backend/sig_parser.py` parses instructions such as "Take 1 tablet twice daily after meals" into
  `{dose_qty, slots, meal, duration_days}`. Two extractors share one normalization layer:
  a regex/lexicon baseline (`method="rule"`) and a fine-tuned spaCy NER model (`method="ner"`).
- `backend/dose_verifier.py` builds the daily schedule and applies Rule 4.
- `backend/run_dose_check.py` is the end-to-end CLI (YOLO count + instruction -> pass/fail).
- `backend/sig_data.py` generates the labelled instruction set; `backend/train_sig_ner.py` trains and evaluates.

### Run (inside the Jetson container nvcr.io/nvidia/l4t-ml:r36.2.0-py3)
```bash
pip install -r requirements_project2.txt
python backend/train_sig_ner.py                 # trains models/sig_ner, writes results/sig_eval.json
python backend/sig_parser.py "Take 2 tabs PO BID for 7 days" --method ner
python backend/run_dose_check.py --sig "Take 1 tablet twice daily after meals" \
    --slot morning --image samples/tray.jpg --weights models/best.pt --method ner
```

### Evaluation
`results/sig_eval.json` reports field-level and exact-match accuracy for the rule baseline vs the NER model
on a synthetic test split (300) and a hand-written test set (28, including typos).

### Limitations
Course prototype, not a clinical tool. English sig formats only; PRN ("as needed") and tapering schedules
are not supported; the synthetic test split shares templates with training data, so the hand-written set
is the more realistic estimate.
