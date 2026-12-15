"""
Smart Park — Provenance check on the CVAT annotation geometry.

WHY THIS EXISTS

While testing whether segmentation masks could improve angle_status, the
segmentation model scored precision 1.0000 and recall 1.0000 against the
annotated set -- 1,114 matches, zero misses, zero false positives. No detector
achieves that against independent ground truth, so the result was treated as a
defect rather than a finding, and traced.

WHAT IT ESTABLISHES

The box and polygon geometry in data/cvat/batch1 was not drawn by hand. It was
produced by CVAT auto-annotation running yolov8n-seg.pt. Three independent
lines of evidence agree:

  1. Agreement is checkpoint-specific, not scale-specific. Only yolov8n-seg
     reproduces the annotations; its own siblings do not.
  2. Polygon vertex counts are 70-110 per vehicle, with 163 distinct values.
     A human clicking outlines produces on the order of 4-20 vertices.
  3. Vertex coordinates are quantised to a 1/480 and 1/640 grid, which is what
     cv2.findContours on a raster mask produces, not freehand clicking.

WHAT IT CHANGES

The attribute labels (angle_status, position_status, clutter_status) are human
judgements and remain valid as labels. The GEOMETRY is a model's output. So:

  * Detection scores on this set measure AGREEMENT WITH THE AUTO-ANNOTATION
    TOOL, not detection accuracy against independent truth. They must be
    described that way.
  * yolov8n-seg must be excluded from any detection comparison on this set,
    because it generated the reference it would be scored against.
  * Attribute scores computed from a NON-annotating detector are not circular
    in the part that matters -- the features come from an independent model and
    the labels are human -- so those remain usable.
  * Any attribute score computed from yolov8n-seg geometry IS circular and is
    an upper bound under label-consistent geometry, not achieved performance.

Usage:
    python scripts/annotation_provenance.py
"""

import collections
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from scripts.eval_end_to_end import match                 # noqa: E402

BATCH = "data/cvat/batch1"
COCO_TWO_WHEELER = [1, 3]

# Segmentation siblings test whether agreement tracks the checkpoint or merely
# the model scale; plain detectors are the models actually used for serving.
CANDIDATES = ["yolov8n-seg.pt", "yolov8s-seg.pt", "yolov8m-seg.pt",
              "yolov8n.pt", "yolov8m.pt"]


def polygon_evidence():
    """Vertex counts and coordinate quantisation from the YOLO label files."""
    lab = BASE / BATCH / "labels"
    counts, denoms = [], collections.Counter()
    for f in sorted(lab.glob("*.txt")):
        for line in f.read_text().split("\n"):
            parts = line.split()
            if len(parts) < 7:
                continue
            vals = [float(v) for v in parts[1:]]
            counts.append(len(vals) // 2)
            # A raster-derived contour lands on k/N for the mask's pixel grid.
            for v in vals[:40]:
                for N in (480, 640):
                    if abs(v * N - round(v * N)) < 1e-6:
                        denoms[N] += 1
    c = np.array(counts)
    return {
        "polygons": int(c.size),
        "vertices_min": int(c.min()), "vertices_max": int(c.max()),
        "vertices_mean": round(float(c.mean()), 1),
        "vertices_median": int(np.median(c)),
        "distinct_vertex_counts": int(len(set(counts))),
        "coords_on_1_over_480_grid": int(denoms[480]),
        "coords_on_1_over_640_grid": int(denoms[640]),
        "interpretation": (
            "70-110 vertices per vehicle on a 1/480 and 1/640 pixel grid is "
            "cv2.findContours over a raster mask. Hand-drawn outlines have on "
            "the order of 4-20 vertices at arbitrary sub-pixel positions."
        ),
    }


def main():
    import cv2
    from ultralytics import YOLO

    rows = list(csv.DictReader(io.open(BASE / BATCH / "manifest.csv",
                                      encoding="utf-8-sig")))
    gt = collections.defaultdict(list)
    for r in rows:
        gt[r["image"]].append(r)
    imgd = BASE / BATCH / "images"
    total = sum(len(v) for v in gt.values())
    names = sorted(gt)

    print(f"annotated instances: {total} across {len(names)} images\n")
    print(f"{'checkpoint':<16} {'recovered':>12}  {'meanIoU':>8}  {'>0.95':>7}  {'>0.99':>7}")

    agree = {}
    for w in CANDIDATES:
        try:
            model = YOLO(w)
        except Exception as e:
            print(f"{w:<16} load failed: {e}")
            continue
        ious = []
        for n in names:
            img = cv2.imread(str(imgd / n))
            if img is None:
                continue
            res = model(img, conf=0.25, classes=COCO_TWO_WHEELER, verbose=False)[0]
            preds = ([[float(v) for v in b.xyxy[0].tolist()] for b in res.boxes]
                     if res.boxes is not None else [])
            gts = [[float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])]
                   for r in gt[n]]
            ious += [v for _, _, v in match(preds, gts, 0.30)]
        a = np.array(ious) if ious else np.zeros(1)
        agree[w] = {
            "recovered": len(ious), "of": total,
            "recovered_fraction": round(len(ious) / total, 4),
            "mean_iou": round(float(a.mean()), 4),
            "median_iou": round(float(np.median(a)), 4),
            "frac_iou_gt_095": round(float((a > 0.95).mean()), 4),
            "frac_iou_gt_099": round(float((a > 0.99).mean()), 4),
        }
        r = agree[w]
        print(f"{w:<16} {r['recovered']:>6}/{total:<5}  {r['mean_iou']:>8.4f}  "
              f"{r['frac_iou_gt_095']:>7.3f}  {r['frac_iou_gt_099']:>7.3f}")

    poly = polygon_evidence()
    print(f"\npolygon vertices: min {poly['vertices_min']}, max "
          f"{poly['vertices_max']}, median {poly['vertices_median']} "
          f"({poly['distinct_vertex_counts']} distinct counts over "
          f"{poly['polygons']} polygons)")
    print(f"coordinates on a 1/480 grid: {poly['coords_on_1_over_480_grid']}, "
          f"on a 1/640 grid: {poly['coords_on_1_over_640_grid']}")

    best = max(agree, key=lambda k: agree[k]["mean_iou"]) if agree else None
    out = {
        "annotated_instances": total, "images": len(names),
        "agreement": agree,
        "polygon_evidence": poly,
        "identified_annotator": best,
        "conclusion": (
            "The geometry in data/cvat/batch1 was generated by CVAT "
            "auto-annotation using yolov8n-seg.pt. Agreement is specific to "
            "that checkpoint and not to its scale: yolov8n-seg recovers every "
            "instance at high IoU while yolov8s-seg and yolov8m-seg behave "
            "like independent models. Detection scores on this set therefore "
            "measure agreement with the annotation tool, not accuracy against "
            "independent ground truth, and yolov8n-seg must be excluded from "
            "detector comparisons on it. The attribute labels are human and "
            "remain valid; attribute scores built from a non-annotating "
            "detector are not circular and remain usable."
        ),
    }
    p = BASE / "data" / "cvat" / "annotation_provenance.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nidentified annotator: {best}")
    print(f"saved: {p}")


if __name__ == "__main__":
    main()
