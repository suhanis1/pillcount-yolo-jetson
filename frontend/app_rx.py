"""
PillCount-Rx: Streamlit page for Project 2 (prescription instruction -> dose schedule
-> Rule 4 dose check against the pill count on the tray).

Run from the repo root:   streamlit run frontend/app_rx.py
"""
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.dose_verifier import check_dose  # noqa: E402

WEIGHTS = ROOT / "models" / "best.pt"
SLOTS = ["morning", "noon", "evening", "bedtime"]
CUSTOM = "Type my own instruction..."
EXAMPLES = [
    "Take 1 tablet twice daily after meals",
    "Take 2 tabs PO BID for 7 days",
    "Take one capsule at bedtime",
    "Take 1 tablet three times a day with food",
    "Take 2 tablets every 6 hours",
    "Take half a tablet once daily",
]
MEAL_LABEL = {"before": "Before meals", "with": "With meals", "after": "After meals"}
CONF_FLOOR = 0.40            # below this a detection is ignored (same as Project 1)


# ------------------------------------------------------------------ detection
@st.cache_resource(show_spinner="Loading pill detector...")
def load_model(path):
    from ultralytics import YOLO
    return YOLO(path)


def split_detections(boxes, confs, class_ids, names, conf_counted):
    """Counted detections (>= threshold) and unsure ones (between floor and threshold)."""
    counted, unsure = [], []
    for b, c, k in zip(boxes, confs, class_ids):
        item = (b, float(c), names[int(k)])
        (counted if c >= conf_counted else unsure).append(item)
    return counted, unsure


def draw_boxes(image, counted, unsure):
    img = image.copy()
    d = ImageDraw.Draw(img)
    for items, color in ((unsure, (150, 150, 150)), (counted, (0, 170, 60))):
        for (x1, y1, x2, y2), conf, name in items:
            d.rectangle([x1, y1, x2, y2], outline=color, width=4)
            d.text((x1 + 4, max(y1 - 14, 0)), f"{name} {conf:.2f}", fill=color)
    return img


def detect(image, conf_counted):
    model = load_model(str(WEIGHTS))
    res = model.predict(image, conf=CONF_FLOOR, verbose=False)[0]
    return split_detections(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(),
                            res.boxes.cls.tolist(), res.names, conf_counted)


# ------------------------------------------------------------------------ page
st.set_page_config(page_title="PillCount-Rx", page_icon="💊", layout="wide")
st.title("PillCount-Rx: Dose Verification")
st.caption("Prescription instruction \u2192 dose schedule \u2192 Rule 4: does the pill count "
           "on the tray match the dose for this time of day?")

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Settings")
    method = st.radio("Instruction parser", ["rule", "ner"],
                      format_func=lambda m: "Rule-based (regex + lexicon)" if m == "rule"
                      else "spaCy NER model")
    conf = st.slider("Confidence threshold (pill is counted)", 0.40, 0.90, 0.60, 0.05)
    source = st.radio("Pill count source",
                      ["Upload photo", "Camera snapshot", "Manual count"])
    st.markdown("---")
    st.caption("Rules 1-3 from Project 1 (target count, wrong pill, bottle batching) are "
               "in the original page `frontend/app.py`. This page adds Rule 4.")

left, right = st.columns(2, gap="large")

# ------------------------------------------------------------- left: the order
with left:
    st.subheader("1. Prescription instruction")
    choice = st.selectbox("Choose an example or type your own", EXAMPLES + [CUSTOM])
    if choice == CUSTOM:
        sig = st.text_input("Instruction", value="Take 1 tablet twice daily after meals")
    else:
        sig = choice
        st.text_input("Instruction", value=sig, disabled=True)
    slot = st.selectbox("Time of day to fill", SLOTS)

# ---------------------------------------------------------- right: the tray
count, class_counts, unsure_n, shown = None, {}, 0, None
with right:
    st.subheader("2. Pills on the tray")
    if source == "Manual count":
        count = int(st.number_input("Number of pills on the tray", 0, 100, 1, 1))
    else:
        if source == "Upload photo":
            f = st.file_uploader("Tray photo", type=["jpg", "jpeg", "png"])
        else:
            f = st.camera_input("Take a photo of the tray")
        if f is None:
            st.info("Provide a photo, or switch to Manual count in the sidebar.")
        elif not WEIGHTS.exists():
            st.error(f"Model weights not found at {WEIGHTS}. Use Manual count instead.")
        else:
            try:
                img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")   # respect phone rotation
                counted, unsure = detect(img, conf)
                count, unsure_n = len(counted), len(unsure)
                for _, _, name in counted:
                    class_counts[name] = class_counts.get(name, 0) + 1
                shown = draw_boxes(img, counted, unsure)
            except Exception as e:                       # keep the page alive
                st.error(f"Detection failed: {e}")
    if shown is not None:
        st.image(shown, caption="Green = counted, grey = unsure (not counted)",
                 use_container_width=True)
        if class_counts:
            st.table(pd.DataFrame({"Pill type": list(class_counts),
                                   "Count": list(class_counts.values())}))
        if unsure_n:
            st.caption(f"{unsure_n} unsure detection(s) were not counted.")

# ------------------------------------------------------------- result section
st.markdown("---")
st.subheader("3. Dose check (Rule 4)")

if not sig.strip():
    st.warning("Enter a prescription instruction.")
elif count is None:
    st.info("Waiting for a pill count.")
else:
    try:
        result = check_dose(sig, slot, count, method)
    except Exception as e:
        st.error(f"The {method} parser failed ({e}). Using the rule-based parser instead.")
        result = check_dose(sig, slot, count, "rule")
    sch = result["schedule"]
    if sch.get("warning"):
        st.warning(sch["warning"])

    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.markdown("**Parsed schedule**")
        if sch["slots"]:
            m1, m2, m3 = st.columns(3)
            m1.metric("Dose each time", f"{sch['dose_qty']}")
            m2.metric("Times per day", sch["freq_per_day"])
            m3.metric("Duration", f"{sch['duration_days']} days" if sch["duration_days"] else "n/a")
            if sch["meal"]:
                st.caption(f"Timing: {MEAL_LABEL[sch['meal']]}")
            st.table(pd.DataFrame(result["daily_schedule"]).rename(
                columns={"slot": "Time of day", "pills": "Pills"}))
        else:
            st.warning("No dosing schedule could be read from this instruction.")
    with c2:
        st.markdown(f"**Check for: {slot}**")
        if result["rule4_pass"]:
            st.success(result["message"])
        else:
            st.error(result["message"])
        k1, k2 = st.columns(2)
        k1.metric("Expected", "n/a" if result["expected_count"] is None else result["expected_count"])
        k2.metric("Detected", result["detected_count"])
        if st.button("Add to history"):
            st.session_state.history.append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "instruction": sig, "slot": slot, "parser": method,
                "expected": result["expected_count"], "detected": result["detected_count"],
                "result": "PASS" if result["rule4_pass"] else "FAIL"})
    with st.expander("Parsed instruction (raw)"):
        st.json(sch)

if st.session_state.history:
    st.markdown("---")
    st.subheader("History")
    hist = pd.DataFrame(st.session_state.history)
    st.dataframe(hist, use_container_width=True, hide_index=True)
    st.download_button("Download history (CSV)", hist.to_csv(index=False),
                       file_name="rx_history.csv", mime="text/csv")
