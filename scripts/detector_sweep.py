"""
Smart Park — Detector sweep on the annotated set.

Both weaknesses measured in the end-to-end evaluation point at the detector
rather than at the attribute classifier:

  clutter_status  0.950 with complete ground-truth neighbourhoods, 0.538 at
                  78% detector recall. Bounded by recall.
  angle_status    0.593 from polygons, 0.519 from axis-aligned boxes.
                  Bounded by the box representation.

This sweeps candidate detectors and confidence thresholds against the 1,114
ground-truth boxes and reports precision, recall and F1, so the choice is made
on measurement rather than preference. Segmentation variants are included
because their masks give a real orientation, which a box cannot.

Usage:
    python scripts/detector_sweep.py
    python scripts/detector_sweep.py --models yolov8m.pt yolov8l.pt yolov8m-seg.pt
"""

import argparse
import collections
import csv
import io
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from scripts.eval_end_to_end import iou, match          # noqa: E402

COCO_TWO_WHEELER = [1, 3]        # bicycle, motorcycle


def load_gt(batch):
    rows = list(csv.DictReader(io.open(BASE / batch / "manifest.csv", encoding="utf-8-sig")))
    gt = collections.defaultdict(list)
    for r in rows:
        gt[r["image"]].append([float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])])
    return gt


def main(a):
    import cv2
    from ultralytics import YOLO

    gt = load_gt(a.batch)
    imgd = BASE / a.batch / "images"
    names = sorted(gt)
    total_gt = sum(len(v) for v in gt.values())
    print(f"ground truth: {total_gt} instances across {len(names)} images\n")

    results = []
    for mname in a.models:
        custom = mname.endswith("vehicle_detector.pt")
        path = str(BASE / "data/models/vehicle_detector.pt") if custom else mname
        try:
            model = YOLO(path)
        except Exception as e:
            print(f"  {mname}: could not load ({e})"); continue
        kw = {} if custom else {"classes": COCO_TWO_WHEELER}
        seg = "-seg" in mname

        # One pass at the lowest threshold; higher thresholds are obtained by
        # filtering, so each model is run over the images only once.
        per_img = {}
        for n in names:
            img = cv2.imread(str(imgd / n))
            if img is None:
                continue
            r = model(img, conf=min(a.confs), verbose=False, **kw)[0]
            if r.boxes is None:
                per_img[n] = []
                continue
            per_img[n] = [([float(v) for v in b.xyxy[0].tolist()], float(b.conf[0]))
                          for b in r.boxes]

        for c in a.confs:
            TP = FP = FN = 0
            for n in names:
                preds = [b for b, s in per_img.get(n, []) if s >= c]
                m = match(preds, gt[n], a.match_iou)
                TP += len(m); FP += len(preds) - len(m); FN += len(gt[n]) - len(m)
            P = TP / (TP + FP) if TP + FP else 0.0
            R = TP / (TP + FN) if TP + FN else 0.0
            F = 2 * P * R / (P + R) if P + R else 0.0
            results.append(dict(model=mname, seg=seg, conf=c, tp=TP, fp=FP, fn=FN,
                                precision=round(P, 4), recall=round(R, 4), f1=round(F, 4)))
            print(f"  {mname:<26} conf {c:<5} P {P:.3f}  R {R:.3f}  F1 {F:.3f}"
                  f"   (TP {TP}, FP {FP}, FN {FN})")
        print()

    best = max(results, key=lambda r: r["f1"]) if results else None
    best_recall = max(results, key=lambda r: r["recall"]) if results else None
    if best:
        print(f"best F1     : {best['model']} @ conf {best['conf']}  F1 {best['f1']}  R {best['recall']}")
        print(f"best recall : {best_recall['model']} @ conf {best_recall['conf']}"
              f"  R {best_recall['recall']}  P {best_recall['precision']}")
    out = BASE / "data" / "cvat" / "detector_sweep.json"
    out.write_text(json.dumps({"ground_truth": total_gt, "match_iou": a.match_iou,
                               "results": results, "best_f1": best,
                               "best_recall": best_recall}, indent=2))
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="data/cvat/batch1")
    ap.add_argument("--models", nargs="+",
                    default=["yolov8m.pt", "yolov8l.pt", "yolov8m-seg.pt"])
    ap.add_argument("--confs", nargs="+", type=float,
                    default=[0.10, 0.15, 0.20, 0.25, 0.35, 0.50])
    ap.add_argument("--match-iou", type=float, default=0.5)
    main(ap.parse_args())
