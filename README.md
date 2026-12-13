# PillCount: Pill Counter and Fill Checker

DATA 690 computer vision project. PillCount uses a camera to find the pills on a tray, counts them, and checks the count against a target amount. It uses a YOLOv8n model that I fine-tuned on a pill dataset, a Python backend for the counting rules, and a Streamlit page for the user interface. The project is built for the NVIDIA Jetson.

## Docker image

I use `nvcr.io/nvidia/l4t-ml:r36.2.0-py3` on the Jetson. It comes with PyTorch 2.1.0, CUDA and OpenCV already installed.

## What is in this repo

- `backend/` has the main logic.
  - `config.py` holds the thresholds and default settings.
  - `detector.py` wraps the YOLO model.
  - `decisions.py` has the three rules, the confidence handling, the overlap check and the count stabilizer.
  - `pipeline.py` has `process_frame()`, which the frontend calls.
- `frontend/app.py` is the Streamlit page.
- `scripts/` has `download_dataset.py`, `train.py`, `run_image.py`, `run_webcam.py` and `evaluate.py`.
- `models/best.pt` is the trained model.
- `outputs/` has the webcam test frame and the frontend screenshots.
- `requirements.txt` lists the Python packages.

## How the counting works

For every image the backend runs the model, drops weak detections, counts the pills of each type and then applies three rules:

1. **Target count:** if the total matches the target it shows "Count correct", otherwise "Short by X" or "Over by X".
2. **Wrong pill:** if a detection is not the expected pill type, it shows "Wrong pill detected" and the box turns red.
3. **Bottle batching:** it reports how many full bottles can be filled from the pills on the tray and how many are left over.

To handle uncertain detections:
- Detections below 40% confidence are ignored.
- Detections between 40% and 60% are drawn in grey as "unsure" and are not counted.
- If boxes overlap a lot, or one box is much bigger than the rest, it shows "Spread pills out" instead of a count.
- If nothing is found it says "No pills detected" instead of 0.
- A count is only accepted after it stays the same for about 1 second (used in the webcam script).

## Model

I fine-tuned YOLOv8n for 40 epochs on the Roboflow Universe "PILL DETECTION" dataset, which has 2,350 images and 5 classes (damaged, empty, faulty, normal, pill). I trained it on a Google Colab T4 GPU and saved the weights as `models/best.pt`.

Validation results on 352 images:

| Class | Precision | Recall | mAP50 |
|---|---|---|---|
| all | 0.897 | 0.909 | 0.918 |
| pill | 0.869 | 0.913 | 0.915 |
| normal | 0.887 | 0.954 | 0.936 |
| faulty | 0.905 | 0.911 | 0.928 |
| damaged | 0.862 | 0.788 | 0.833 |
| empty | 0.964 | 0.978 | 0.979 |

The overall mAP50-95 is 0.781, and inference took about 3.6 ms per image on the T4.

## Running the frontend

On my MacBook:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install streamlit opencv-python numpy pandas ultralytics
    streamlit run frontend/app.py

The page opens at http://localhost:8501. In the sidebar I can choose the input (uploaded photo, webcam snapshot or demo mode), the target count, the bottle size, the expected pill type and the confidence threshold. The page shows the image with boxes, a table with the count per pill type, the total in large text, a status banner and a count history that can be downloaded as a CSV file. Demo mode uses simulated detections, so the rules can be shown without a photo. Screenshots are in `outputs/frontend_screenshots/`.

## Running the backend on the Jetson

    git clone https://github.com/suhanis1/pillcount-yolo-jetson.git
    cd pillcount-yolo-jetson
    sudo docker run -it --rm --runtime nvidia --network host \
      --device /dev/video0 \
      -v $(pwd):/workspace/pillcount-yolo-jetson \
      -w /workspace/pillcount-yolo-jetson \
      nvcr.io/nvidia/l4t-ml:r36.2.0-py3 bash

Inside the container I install the packages without dependencies so the GPU build of PyTorch is not replaced:

    pip install --no-deps ultralytics ultralytics-thop
    pip install pyyaml tqdm scipy requests pandas psutil py-cpuinfo

Then I can run the scripts:

    python3 scripts/run_image.py sample_images/test1.jpg --target 30 --bottle 30 --expected normal
    python3 scripts/run_webcam.py --target 30 --bottle 30 --expected normal
    python3 scripts/evaluate.py labels.csv

`evaluate.py` expects a CSV file with the columns `image,true_count`.

## What I have tested so far

- On the Jetson, inside the Docker container: PyTorch sees the GPU, the Ultralytics and OpenCV imports work, the decision rules give the right messages on test detections, and the USB webcam captures a 640x480 frame (`outputs/webcam_test.jpg`).
- On the MacBook: the Streamlit page works with uploaded photos and with demo mode.

Two example photos (confidence threshold 0.60, expected type `normal`):
- Photo 1 had 10 round pills. The app counted 6, showed 2 as unsure and missed 2.
- Photo 2 had 10 round pills and 1 oval pill. The app counted 10 ("Count correct", 1 full bottle of 10, 0 leftover) and showed the oval pill in grey as unsure.

The results change with the angle and the lighting, so the count is not always exact yet.

## Limitations and next steps

- The dataset classes are quality-inspection labels (normal, faulty, damaged, empty, pill), not tablet and capsule types. The counter currently counts every detected class, so the wrong-pill rule only works for these classes.
- Next I want to take my own photos with the Jetson webcam, label them in Roboflow and fine-tune the model again.
- I also still need to run the frontend on the Jetson and test 20 piles with known counts (exact-count rate and mean absolute error).
## Project 2: PillCount-Rx (prescription instruction parsing and dose verification)

For Project 2 I added NLP on top of the counter. The app reads a prescription instruction such as "Take 1 tablet twice daily after meals", turns it into a dose schedule, and checks that the pills on the tray match the dose for a chosen time of day. This is a new Rule 4 (dose match) next to the three existing rules.

### What is new

- `backend/sig_parser.py` parses the instruction into `dose_qty`, `slots`, `meal` and `duration_days`. Two extractors share one normalization step: a rule-based parser (regex and a lexicon of sig abbreviations such as BID and QHS) and a spaCy NER model.
- `backend/dose_verifier.py` builds the daily schedule and applies Rule 4.
- `backend/run_dose_check.py` runs the whole check: YOLO count plus instruction gives pass or fail.
- `backend/sig_data.py` generates the labelled instructions and `backend/train_sig_ner.py` trains and evaluates the NER model.
- `models/sig_ner/` is the trained NER model, `data/` holds the instruction datasets and `results/sig_eval.json` holds the evaluation.

### Results

The NER model was trained on 1,500 generated instructions with abbreviations, word-order changes and typos. Exact-match accuracy of the full schedule:

| Test set | Rule parser | NER model |
| --- | --- | --- |
| Hand-written, 28 instructions | 89.3% | 96.4% |
| Generated, 300 instructions | 91.0% | 99.7% |

The generated test set uses the same templates as the training data, so the hand-written set is the more realistic estimate.

### Running it on the Jetson

Start the container from the Project 1 section, then:

    source scripts/setup_rx.sh
    python3 backend/sig_parser.py "Take 2 tabs PO BID for 7 days" --method rule
    python3 backend/run_dose_check.py --sig "Take 1 tablet twice daily after meals" \
        --slot morning --image sample_images/test2.jpg --weights models/best.pt --method rule

`outputs/webcam_test.jpg` is a test frame from the Jetson webcam and does not contain any pills, so on the Jetson I used it only to check that the whole pipeline runs (container, GPU, webcam, detector and Rule 4). The detector still returned two false detections on it, so this frame checks that the pipeline runs, not that counting is accurate. For counting accuracy I use the tray photos in `sample_images/`.

I trained the NER model on my MacBook (`python3 backend/train_sig_ner.py`). On the Jetson it parses correctly with `sig_parser.py --method ner`, but running it together with the detector crashes in spaCy's ARM math library, so I use `--method rule` there. On the MacBook both methods work, for example `python3 backend/run_dose_check.py --sig "Take 1 tablet BID" --slot morning --count 1 --method ner`.

### Limitations

This is a course prototype, not a clinical tool. It handles English sig formats only. "As needed" (PRN) and tapering schedules are not supported, and it does not identify specific drugs.

### Project 2 frontend

`frontend/app_rx.py` is the Streamlit page for Rule 4. I run it on my MacBook:

    source .venv-rx/bin/activate
    pip install streamlit ultralytics pandas pillow
    streamlit run frontend/app_rx.py

I choose or type a prescription instruction, pick the time of day, and give the pill count by uploading a tray photo, taking a camera snapshot, or entering the count by hand. The page shows the parsed schedule (dose, times per day, meal timing, duration), the pills expected for the chosen time of day, and a pass or fail result for Rule 4. The sidebar switches between the rule-based parser and the spaCy NER model. Checks can be added to a history table and downloaded as a CSV. Screenshots are in `outputs/frontend_screenshots/` (the Project 2 page screenshots are the ones dated December 2026, plus `rx_photo_pass.png`, `rx_photo_fail.png` and `jetson_run_rule4.png`), and the two test photos are `sample_images/test1.jpg` and `sample_images/test2.jpg`.

### Photo-mode screenshots
![Photo mode: Rule 4 pass](outputs/frontend_screenshots/rx_photo_pass.png)
![Photo mode: Rule 4 fail](outputs/frontend_screenshots/rx_photo_fail.png)

### Jetson run (rule-based parser)
The following output is from the Jetson container, running `backend/run_dose_check.py` with `--method rule` on `sample_images/test2.jpg` (rule parser + YOLO + Rule 4 end to end).

![Jetson run: rule parser + YOLO + Rule 4](outputs/frontend_screenshots/jetson_run_rule4.png)

On the Jetson the script prints its complete result and then the process aborts with a memory error on exit (`corrupted size vs. prev_size`). The result is complete, but the exit is not clean. This is a known limitation, along with the NER crash described above.
