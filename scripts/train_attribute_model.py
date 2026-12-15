"""
Smart Park — Train and persist the per-vehicle attribute classifier.

Unlike train_attribute_probe.py, which cross-validates and discards each fold's
model, this trains one model on all available data and saves it for use at
inference time.

Training uses features computed from DETECTOR-PREDICTED boxes, matched to
ground-truth instances by IoU, because that is what the model will see when it
runs. Training on annotated polygons and then serving detector boxes would be a
train/serve mismatch, and the measured gap between the two is large
(clutter_status 0.950 on complete ground-truth neighbourhoods against 0.538 on
detector output).

The saved artefact contains the feature scaler and the three binary heads, so
the runtime has no dependency on this script.

Usage:
    python scripts/train_attribute_model.py
    python scripts/train_attribute_model.py --model custom --conf 0.25
"""

import argparse
import collections
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from compliance.instance_features import (instance_geometry,
                                          mask_orientation)
from scripts.eval_end_to_end import (          # noqa: E402  (path set above)
    box_geometry, match, fit_logreg, predict, metrics, trivial, ATTRS,
)

OUT_PATH = BASE / "data" / "models" / "attribute_classifier.pt"


def main(a):
    import cv2
    from ultralytics import YOLO

    rows = list(csv.DictReader(io.open(BASE / a.batch / "manifest.csv", encoding="utf-8-sig")))
    gt = collections.defaultdict(list)
    for r in rows:
        gt[r["image"]].append(r)

    if a.model == "custom":
        mpath, kw = str(BASE / "data/models/vehicle_detector.pt"), {}
    else:
        # Must match the detector the server actually runs, otherwise the
        # model is fitted on one box distribution and served another.
        mpath, kw = (a.weights or "yolov8m.pt"), {"classes": [1, 3]}
    model = YOLO(mpath)
    print(f"detector for feature generation: {mpath}  conf={a.conf}")

    X, lab = [], []
    imgd = BASE / a.batch / "images"
    for i, (name, recs) in enumerate(sorted(gt.items()), 1):
        img = cv2.imread(str(imgd / name))
        if img is None:
            continue
        H, W = img.shape[:2]
        res = model(img, conf=a.conf, verbose=False, **kw)[0]
        preds = ([[float(v) for v in b.xyxy[0].tolist()] for b in res.boxes]
                 if res.boxes is not None else [])
        if not preds:
            continue
        # Mask orientation when a segmentation checkpoint is in use. The
        # runtime reads uses_mask_orientation off the saved checkpoint, so the
        # features here and at serve time cannot diverge.
        angles = None
        if a.seg:
            polys = getattr(getattr(res, "masks", None), "xy", None)
            angles = [mask_orientation(polys[k]) if polys is not None
                      and k < len(polys) else None for k in range(len(preds))]
        F = instance_geometry(preds, W, H, angles=angles,
                              include_box_angle=a.seg and a.with_box_angle)
        gts = [[float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])] for r in recs]
        for pi, gi, _ in match(preds, gts, a.match_iou):
            X.append(F[pi]); lab.append(recs[gi])
        if i % 25 == 0:
            print(f"   {i}/{len(gt)} images", flush=True)

    X = np.asarray(X, np.float32)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    print(f"\ntraining on {len(Xs)} matched instances, {Xs.shape[1]} features\n")

    heads, report = {}, {}
    for attr, (neg, pos) in ATTRS.items():
        y = np.array([1 if r[attr] == pos else 0 for r in lab])
        npos, nneg = int(y.sum()), int((1 - y).sum())
        lin = fit_logreg(Xs, y, pos_weight=nneg / max(1, npos))
        # Training-set fit only. This is NOT a performance estimate -- the
        # honest cross-validated figures come from eval_end_to_end.py.
        m = metrics(y, predict(lin, Xs)); tb = trivial(y)
        print(f"  {attr:<18} train-fit macro-F1 {m['macro_f1']:.3f}  "
              f"(trivial {tb['macro_f1']:.3f})  positives {npos}/{len(y)}")
        heads[attr] = {"w": lin.weight.detach().numpy().tolist(),
                       "b": float(lin.bias.detach().numpy()[0])}
        report[attr] = {"train_fit_macro_f1": m["macro_f1"],
                        "trivial_macro_f1": tb["macro_f1"],
                        "positive_rate": float(y.mean())}

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "version": 1,
        "attrs": {k: list(v) for k, v in ATTRS.items()},
        "mean": mu.tolist(),
        "std": sd.tolist(),
        "heads": heads,
        "detector_used_for_training": mpath,
        "uses_mask_orientation": bool(a.seg),
        "conf": a.conf,
        "match_iou": a.match_iou,
        "n_train": int(len(Xs)),
        "train_fit": report,
        "note": ("Trained on detector-box features so that training and "
                 "inference see the same representation. Cross-validated "
                 "performance is reported by eval_end_to_end.py; the "
                 "train_fit values here are not a performance estimate."),
    }, OUT_PATH)
    print(f"\nsaved: {OUT_PATH}")
    (BASE / "data" / "cvat" / "attribute_model_card.json").write_text(
        json.dumps({"artefact": str(OUT_PATH.relative_to(BASE)),
                    "n_train": int(len(Xs)), "train_fit": report,
                    "detector": mpath}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="data/cvat/batch1")
    ap.add_argument("--model", default="stock", choices=["stock", "custom"])
    ap.add_argument("--seg", action="store_true",
                    help="take orientation from segmentation masks instead of "
                         "the box aspect-ratio proxy (requires a -seg "
                         "checkpoint); lifts angle_status 0.519 -> 0.595")
    ap.add_argument("--with-box-angle", action="store_true", default=True,
                    help="with --seg, also keep the box proxy as a feature")
    ap.add_argument("--weights", default=None,
                    help="stock checkpoint to generate features with "
                         "(must match settings.VEHICLE_MODEL at serve time)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--match-iou", type=float, default=0.5)
    main(ap.parse_args())
