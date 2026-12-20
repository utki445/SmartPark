"""
Smart Park — Feature-group ablation B1-B7 on the mask-based pipeline (Table 13).

Requested by the supervisor (20 Dec 2026): train the classifiers on six
additional combinations of the three feature groups, with every other setting
held at the values that produced Table 13, and reproduce B7 in the same run as
a consistency check.

Feature groups (1-based indices of Table 8 in the manuscript, i.e. the
15-column output of instance_geometry(..., include_box_angle=True)):

    I  instance geometry            2 aspect, 3 area, 4 u_x, 5 u_y
    N  neighbourhood / context      6 d_min, 7 mean of 3, 8-10 counts r=0.10/0.15/0.20,
                                    11 detections n, 12 relative area R_i
    O  orientation                  1 folded angle, 13 frame deviation,
                                    14 local deviation, 15 box-diagonal proxy

    B1 I   B2 N   B3 O   B4 I+N   B5 I+O   B6 N+O   B7 I+N+O (Table 13)

Note: O is not free of neighbourhood information. Feature 14 compares the
angle with the median of the three nearest neighbours and feature 13 with the
whole photograph, so B3 and B5 still carry some arrangement information.

Held fixed (identical code paths to scripts/eval_system_level.py --seg):
  * yolov8s-seg.pt, COCO classes {1,3}, inference floor 0.05, kept at conf >= 0.25
  * greedy IoU >= 0.50 matching -> the same 898 matched detections
  * features over ALL retained detections of the photograph
  * 5-fold image-grouped CV, 10 repeats with seeds 42..51
  * logistic regression (fit_logreg, seed 0, 300 epochs, Adam lr 0.05, wd 1e-3,
    positive-class weight from the training fold)
  * standardisation fitted on the training fold only (mean, population sd + 1e-6)
  * headline = mean over repeats of conditional macro-F1; 95% interval from
    2,000 image-clustered bootstrap draws of that mean (seed 42)
  * effective recall over all annotated positives
Paired differences (B4-B1, B7-B1, B7-B4, ...) use the same bootstrap draws.

Usage:
    python scripts/eval_feature_groups.py            # detector run cached
    python scripts/eval_feature_groups.py --refresh  # re-run the detector
Outputs: data/cvat/feature_groups.json, data/cvat/feature_groups_table.csv
"""
import argparse
import collections
import csv
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from compliance.instance_features import (FEATURE_NAMES_WITH_BOX_ANGLE,  # noqa: E402
                                          instance_geometry, mask_orientation)
from scripts.eval_end_to_end import ATTRS, match, metrics  # noqa: E402
from scripts.eval_system_level import oof_predictions  # noqa: E402

COCO_TWO_WHEELER = [1, 3]
GROUPS = {"I": [1, 2, 3, 4], "N": [5, 6, 7, 8, 9, 10, 11], "O": [0, 12, 13, 14]}
CONFIGS = {"B1": "I", "B2": "N", "B3": "O", "B4": "IN", "B5": "IO", "B6": "NO", "B7": "INO"}
LABEL = {"B1": "Instance geometry only", "B2": "Neighbourhood geometry only", "B3": "Orientation only",
         "B4": "Instance + neighbourhood", "B5": "Instance + orientation",
         "B6": "Neighbourhood + orientation", "B7": "All three groups"}
CONTRASTS = [("B4", "B1"), ("B7", "B5"), ("B7", "B1"), ("B6", "B3"), ("B7", "B4"), ("B7", "B6")]
TABLE13 = {"angle_status": 0.5938, "position_status": 0.7873, "clutter_status": 0.5857}


def detect(a):
    import cv2
    from ultralytics import YOLO
    rows = list(csv.DictReader(io.open(BASE / a.batch / "manifest.csv", encoding="utf-8-sig")))
    gt = collections.defaultdict(list)
    for r in rows:
        gt[r["image"]].append(r)
    model = YOLO(a.weights)
    per_img, t0 = {}, time.time()
    for i, (name, recs) in enumerate(sorted(gt.items()), 1):
        img = cv2.imread(str(BASE / a.batch / "images" / name))
        H, W = img.shape[:2]
        res = model(img, conf=a.sweep_floor, classes=COCO_TWO_WHEELER, verbose=False)[0]
        preds, scores, angs = [], [], []
        if res.boxes is not None:
            polys = getattr(getattr(res, "masks", None), "xy", None)
            for k, b in enumerate(res.boxes):
                preds.append([float(v) for v in b.xyxy[0].tolist()])
                scores.append(float(b.conf[0]))
                angs.append(mask_orientation(polys[k]) if (polys is not None and k < len(polys)) else None)
        per_img[name] = dict(preds=preds, scores=scores, angs=angs,
                             gts=[[float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])] for r in recs],
                             labels=[{k: r[k] for k in ATTRS} for r in recs], W=W, H=H)
        if i % 25 == 0:
            print(f"   {i}/{len(gt)} images ({time.time() - t0:.0f}s)", flush=True)
    return per_img


def main(a):
    cache = BASE / "build" / "feature_groups_detections.json"
    if a.refresh or not cache.exists():
        per_img = detect(a)
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps(per_img))
    per_img = json.loads(cache.read_text())

    Xs, G, L = [], [], collections.defaultdict(list)
    pos_total = collections.Counter()
    for name, v in sorted(per_img.items()):
        keep = [i for i, s in enumerate(v["scores"]) if s >= a.conf]
        kp = [v["preds"][i] for i in keep]
        ka = [v["angs"][i] for i in keep]
        m = match(kp, v["gts"], a.match_iou)
        F = instance_geometry(kp, v["W"], v["H"], angles=ka, include_box_angle=True)
        for lab in v["labels"]:
            for attr, (neg, pos) in ATTRS.items():
                pos_total[attr] += lab[attr] == pos
        for pi, gi, _ in m:
            Xs.append(F[pi]); G.append(name)
            for attr, (neg, pos) in ATTRS.items():
                L[attr].append(1 if v["labels"][gi][attr] == pos else 0)
    X = np.asarray(Xs, np.float32); G = np.asarray(G)
    n_det = [sum(s >= a.conf for s in v["scores"]) for v in per_img.values()]
    print(f"matched detections: {len(X)}   detections per photograph: {min(n_det)}-{max(n_det)}")

    img_idx = collections.defaultdict(list)
    for k, nm in enumerate(G):
        img_idx[nm].append(k)
    images = sorted(img_idx)
    rng = np.random.RandomState(a.seed)
    draws = [[images[i] for i in rng.randint(0, len(images), len(images))] for _ in range(a.boot)]
    draw_ix = [np.asarray([k for n in d for k in img_idx[n]], np.int64) for d in draws]

    def boot_means(y, P):
        out = []
        for ix in draw_ix:
            if len(set(y[ix].tolist())) < 2:
                out.append(np.nan); continue
            out.append(np.mean([metrics(y[ix], p[ix])["macro_f1"] for p in P]))
        return np.asarray(out)

    res, bm = {}, {}
    for cfg, gs in CONFIGS.items():
        cols = sorted(c for g in gs for c in GROUPS[g])
        res[cfg] = dict(label=LABEL[cfg], groups="+".join(gs), feature_indices_1based=[c + 1 for c in cols],
                        features=[FEATURE_NAMES_WITH_BOX_ANGLE[c] for c in cols], attributes={})
        for attr in ATTRS:
            y = np.asarray(L[attr], np.int64)
            _, per_rep, P = oof_predictions(X[:, cols], y, G, a.folds, a.repeats, a.seed)
            b = boot_means(y, P); bm[(cfg, attr)] = b
            eff = float(np.mean([int(((p == 1) & (y == 1)).sum()) / pos_total[attr] for p in P]))
            res[cfg]["attributes"][attr] = dict(
                conditional_macro_f1=round(float(np.mean(per_rep)), 4),
                ci95=[round(float(np.nanpercentile(b, 2.5)), 4), round(float(np.nanpercentile(b, 97.5)), 4)],
                across_repeat_sd=round(float(np.std(per_rep)), 4),
                effective_recall=round(eff, 4), valid_draws=int(np.isfinite(b).sum()))
            r = res[cfg]["attributes"][attr]
            print(f"{cfg} {gs:<3} {attr:<16} {r['conditional_macro_f1']:.4f} {r['ci95']}  eff.rec {eff:.4f}", flush=True)

    diffs = {}
    for hi, lo in CONTRASTS:
        for attr in ATTRS:
            d = bm[(hi, attr)] - bm[(lo, attr)]
            pt = res[hi]["attributes"][attr]["conditional_macro_f1"] - res[lo]["attributes"][attr]["conditional_macro_f1"]
            diffs[f"{hi}-{lo}:{attr}"] = dict(difference=round(pt, 4),
                                              ci95=[round(float(np.nanpercentile(d, 2.5)), 4),
                                                    round(float(np.nanpercentile(d, 97.5)), 4)])
    check = {attr: dict(reproduced=res["B7"]["attributes"][attr]["conditional_macro_f1"], table13=v,
                        match=abs(res["B7"]["attributes"][attr]["conditional_macro_f1"] - v) < 5e-4)
             for attr, v in TABLE13.items()}
    out = dict(settings=dict(weights=a.weights, conf=a.conf, inference_floor=a.sweep_floor, match_iou=a.match_iou,
                             folds=a.folds, repeats=a.repeats, seeds=[a.seed + r for r in range(a.repeats)],
                             bootstrap_draws=a.boot, bootstrap_seed=a.seed, matched=int(len(X)),
                             detections_per_photograph=[int(min(n_det)), int(max(n_det))]),
               groups={k: [c + 1 for c in v] for k, v in GROUPS.items()},
               note="Orientation group features 13-14 use the frame and the 3 nearest neighbours, so O is not "
                    "free of arrangement information.",
               configurations=res, paired_differences=diffs, b7_consistency_check=check)
    (BASE / "data" / "cvat" / "feature_groups.json").write_text(json.dumps(out, indent=2))
    with open(BASE / "data" / "cvat" / "feature_groups_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["configuration", "feature_groups", "feature_indices", "attribute", "conditional_macro_f1",
                    "ci_low", "ci_high", "across_repeat_sd", "effective_recall"])
        for cfg, r in res.items():
            for attr, m in r["attributes"].items():
                w.writerow([cfg, r["label"], " ".join(map(str, r["feature_indices_1based"])), attr,
                            m["conditional_macro_f1"], m["ci95"][0], m["ci95"][1], m["across_repeat_sd"],
                            m["effective_recall"]])
    print("\nB7 consistency:", json.dumps(check))
    for k, v in diffs.items():
        print(f"  {k:<28} {v['difference']:+.4f} {v['ci95']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="data/cvat/batch1")
    ap.add_argument("--weights", default="yolov8s-seg.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--sweep-floor", type=float, default=0.05)
    ap.add_argument("--match-iou", type=float, default=0.5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--refresh", action="store_true")
    main(ap.parse_args())
