"""
End-to-end check: YOLOv8n pill count + prescription instruction -> Rule 4 result.

Examples (run from repo root):
  python backend/run_dose_check.py --sig "Take 1 tablet twice daily after meals" \
      --slot morning --image samples/tray.jpg --weights models/best.pt --method ner
  python backend/run_dose_check.py --sig "Take 2 tabs QID" --slot noon --count 2   # no image needed
"""
import argparse
import json
from collections import Counter
from pathlib import Path

try:
    from .dose_verifier import check_dose
except ImportError:
    from dose_verifier import check_dose


def count_pills(image_path, weights="models/best.pt", conf=0.25, out_dir="results"):
    """Run YOLOv8 on an image. Returns (total, per-class counts, annotated image path)."""
    from ultralytics import YOLO
    model = YOLO(weights)
    res = model.predict(image_path, conf=conf, verbose=False)[0]
    classes = Counter(res.names[int(c)] for c in res.boxes.cls.tolist())
    Path(out_dir).mkdir(exist_ok=True)
    out = str(Path(out_dir) / f"annotated_{Path(image_path).name}")
    res.save(filename=out)
    return len(res.boxes), dict(classes), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sig", required=True, help="prescription instruction text")
    ap.add_argument("--slot", required=True, choices=["morning", "noon", "evening", "bedtime"])
    ap.add_argument("--image", help="tray image")
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--count", type=int, help="skip detection and use this count")
    ap.add_argument("--method", default="rule", choices=["rule", "ner"])
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()

    extra = {}
    if a.count is not None:
        n = a.count
    elif a.image:
        n, classes, annotated = count_pills(a.image, a.weights, a.conf)
        extra = {"class_counts": classes, "annotated_image": annotated}
    else:
        ap.error("provide --image or --count")

    result = check_dose(a.sig, a.slot, n, a.method)
    result.update(extra)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
