"""
Smart Park — End-to-end evaluation on the CVAT dataset.

Two experiments, both on the 100 annotated images (1,114 ground-truth
instances). Neither uses the annotations as model input.

  E-A  Detection quality. Runs each candidate detector over the images and
       matches predictions to ground-truth boxes by IoU, reporting precision,
       recall and F1 at several IoU thresholds. This is a reproducible
       detector evaluation on data that IS retained, unlike the Colab
       training metrics which cannot be regenerated.

  E-B  End-to-end attribute classification. Geometry features are recomputed
       from the DETECTOR'S OWN predicted boxes rather than from the annotated
       polygons, and attribute labels are transferred from the matched
       ground-truth instance. This converts the previously reported
       annotation-derived figures from an upper bound into a system result.

Evaluation protocol is unchanged from train_attribute_probe.py: five-fold
cross-validation grouped by image, metrics reported against the trivial
majority-class classifier.

  --model gt is the control experiment. It feeds the ground-truth boxes
       through the same box-geometry features, giving a complete
       neighbourhood but no polygon shape, and isolates whether degradation
       under detector output comes from box features or from missed
       detections. Writes data/cvat/control_gt_boxes.json.

Usage:
    python scripts/eval_end_to_end.py --model stock
    python scripts/eval_end_to_end.py --model custom
    python scripts/eval_end_to_end.py --model gt
"""

import argparse
import collections
import csv
import io
import json
import pathlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from compliance.instance_features import instance_geometry

ATTRS = {
    "angle_status": ("proper", "wrong_angle"),
    "position_status": ("inside", "outside"),
    "clutter_status": ("no", "yes"),
}


# ── geometry ──────────────────────────────────────────────────────────

def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    u = aa + bb - inter
    return inter / u if u > 0 else 0.0


def match(preds, gts, thr):
    """Greedy highest-IoU matching, one prediction per ground truth."""
    pairs = sorted(((iou(p, g), pi, gi)
                    for pi, p in enumerate(preds) for gi, g in enumerate(gts)),
                   reverse=True)
    used_p, used_g, out = set(), set(), []
    for v, pi, gi in pairs:
        if v < thr or pi in used_p or gi in used_g:
            continue
        used_p.add(pi); used_g.add(gi); out.append((pi, gi, v))
    return out


def box_geometry(boxes, W, H):
    """Box-only features, kept as a thin alias so the numbers this harness
    has already reported stay reproducible.

    The implementation lives in compliance/instance_features.py, which the
    trainer and the runtime also import. It used to be copied into three
    files, each asking the reader to keep them in step by hand; that is the
    mechanism by which a model gets fitted on one representation and served
    another, so there is now exactly one copy.
    """
    return instance_geometry(boxes, W, H)


# ── model / metrics ───────────────────────────────────────────────────

def fit_logreg(X, y, epochs=300, lr=0.05, wd=1e-3, pos_weight=None, seed=0):
    # Seeded initialisation: without it every re-run starts from different
    # weights and results drift by up to ~0.002 macro-F1 between runs.
    torch.manual_seed(seed)
    Xt = torch.from_numpy(X).float(); yt = torch.from_numpy(y).float()
    lin = nn.Linear(Xt.shape[1], 1)
    opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=wd)
    pw = torch.tensor([pos_weight]) if pos_weight else None
    lf = nn.BCEWithLogitsLoss(pos_weight=pw)
    for _ in range(epochs):
        opt.zero_grad(); lf(lin(Xt).squeeze(1), yt).backward(); opt.step()
    return lin


def predict(lin, X):
    with torch.no_grad():
        return (torch.sigmoid(lin(torch.from_numpy(X).float()).squeeze(1)).numpy() >= 0.5).astype(int)


def metrics(yt, yp):
    tp = int(((yp == 1) & (yt == 1)).sum()); fp = int(((yp == 1) & (yt == 0)).sum())
    fn = int(((yp == 0) & (yt == 1)).sum()); tn = int(((yp == 0) & (yt == 0)).sum())
    def prf(t, f, g):
        p = t / (t + f) if t + f else 0.0
        r = t / (t + g) if t + g else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)
    p1, r1, f1 = prf(tp, fp, fn); p0, r0, f0 = prf(tn, fn, fp)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, acc=(tp + tn) / max(1, len(yt)),
                macro_f1=(f1 + f0) / 2, bal=(r1 + r0) / 2,
                p1=p1, r1=r1, f1=f1, p0=p0, r0=r0, f0=f0)


def trivial(y):
    return metrics(y, np.full_like(y, 1 if y.mean() >= 0.5 else 0))


def grouped_folds(groups, k, seed=42):
    u = sorted(set(groups)); rng = np.random.RandomState(seed); rng.shuffle(u)
    a = {g: i % k for i, g in enumerate(u)}
    return np.array([a[g] for g in groups])


# ── main ──────────────────────────────────────────────────────────────

def main(a):
    import cv2

    mani = BASE / a.batch / "manifest.csv"
    imgd = BASE / a.batch / "images"
    rows = list(csv.DictReader(io.open(mani, encoding="utf-8-sig")))
    gt = collections.defaultdict(list)
    for r in rows:
        gt[r["image"]].append(r)

    if a.model == "gt":
        mpath, model = "ground-truth boxes (control)", None
    else:
        from ultralytics import YOLO
        if a.model == "custom":
            mpath, kw = str(BASE / "data/models/vehicle_detector.pt"), {}
        else:
            # --weights lets a different stock checkpoint be evaluated without
            # changing the default, so every previously reported number stays
            # reproducible with the same command line.
            mpath, kw = (a.weights or "yolov8m.pt"), {"classes": [1, 3]}
        model = YOLO(mpath)
    print(f"detector: {mpath}   conf={a.conf}\n")

    per_img, t0 = {}, time.time()
    for i, (name, recs) in enumerate(sorted(gt.items()), 1):
        img = cv2.imread(str(imgd / name))
        if img is None:
            continue
        H, W = img.shape[:2]
        gts = [[float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])] for r in recs]
        if model is None:
            preds = [list(g) for g in gts]
        else:
            res = model(img, conf=a.conf, verbose=False, **kw)[0]
            preds = ([[float(v) for v in b.xyxy[0].tolist()] for b in res.boxes]
                     if res.boxes is not None else [])
        per_img[name] = dict(preds=preds, gts=gts, recs=recs, W=W, H=H)
        if i % 25 == 0:
            print(f"   {i}/{len(gt)} images ({time.time()-t0:.0f}s)", flush=True)

    # ---- E-A detection quality ----
    print("\n" + "=" * 68)
    print("E-A  DETECTION QUALITY on the CVAT set (reproducible: data retained)")
    print("=" * 68)
    det = {}
    for thr in (0.30, 0.50, 0.70):
        TP = FP = FN = 0
        for v in per_img.values():
            m = match(v["preds"], v["gts"], thr)
            TP += len(m); FP += len(v["preds"]) - len(m); FN += len(v["gts"]) - len(m)
        P = TP / (TP + FP) if TP + FP else 0.0
        R = TP / (TP + FN) if TP + FN else 0.0
        F = 2 * P * R / (P + R) if P + R else 0.0
        det[f"iou{thr}"] = dict(tp=TP, fp=FP, fn=FN, precision=P, recall=R, f1=F)
        print(f"  IoU>={thr:.2f}   TP {TP:>5}  FP {FP:>5}  FN {FN:>5}   "
              f"P {P:.4f}  R {R:.4f}  F1 {F:.4f}")
    tot_gt = sum(len(v["gts"]) for v in per_img.values())
    tot_pr = sum(len(v["preds"]) for v in per_img.values())
    print(f"\n  ground-truth instances {tot_gt}   predictions {tot_pr}")

    # ---- E-B attributes from detector output ----
    print("\n" + "=" * 68)
    print("E-B  ATTRIBUTES FROM DETECTOR OUTPUT (geometry from predicted boxes)")
    print("=" * 68)
    X, lab, grp = [], [], []
    for name, v in per_img.items():
        if not v["preds"]:
            continue
        F = box_geometry(v["preds"], v["W"], v["H"])
        for pi, gi, _ in match(v["preds"], v["gts"], a.match_iou):
            X.append(F[pi]); lab.append(v["recs"][gi]); grp.append(name)
    X = np.asarray(X, np.float32)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    grp = np.array(grp)
    print(f"  matched instances usable for training: {len(X)} of {tot_gt} "
          f"({len(X)/tot_gt*100:.1f}% of ground truth) across {len(set(grp))} images")
    print(f"  (unmatched ground-truth instances are missed detections and are\n"
          f"   excluded from attribute training, which is the honest treatment)\n")

    folds = grouped_folds(grp, a.folds, a.seed)
    out = {"detector": mpath, "conf": a.conf, "match_iou": a.match_iou,
           "detection": det, "matched": int(len(X)), "ground_truth": int(tot_gt),
           "attributes": {}}
    preds_all = {}
    for attr, (neg, pos) in ATTRS.items():
        y = np.array([1 if r[attr] == pos else 0 for r in lab])
        ms = []
        pa = np.zeros(len(y), int)
        for f in range(a.folds):
            tr, te = folds != f, folds == f
            if te.sum() == 0 or y[tr].sum() == 0:
                continue
            npos, nneg = int(y[tr].sum()), int((1 - y[tr]).sum())
            lin = fit_logreg(X[tr], y[tr], pos_weight=nneg / max(1, npos))
            yp = predict(lin, X[te]); pa[te] = yp
            ms.append(metrics(y[te], yp))
        preds_all[attr] = pa
        mf = np.mean([m["macro_f1"] for m in ms]); sf = np.std([m["macro_f1"] for m in ms])
        ba = np.mean([m["bal"] for m in ms]); ac = np.mean([m["acc"] for m in ms])
        tb = trivial(y)
        print(f"{attr}  (positive '{pos}': {int(y.sum())}/{len(y)} = {y.mean()*100:.1f}%)")
        print(f"   macro-F1 {mf:.3f} +/- {sf:.3f}   balanced acc {ba:.3f}   accuracy {ac:.3f}")
        print(f"   trivial baseline: macro-F1 {tb['macro_f1']:.3f}  accuracy {tb['acc']:.3f}")
        print(f"   gain over trivial: {mf-tb['macro_f1']:+.3f} macro-F1\n")
        out["attributes"][attr] = dict(macro_f1=float(mf), macro_f1_std=float(sf),
                                       balanced_acc=float(ba), accuracy=float(ac),
                                       trivial_macro_f1=float(tb["macro_f1"]),
                                       trivial_accuracy=float(tb["acc"]),
                                       positive_rate=float(y.mean()))
    yv = np.array([1 if r["parking_status"] == "violation" else 0 for r in lab])
    pv = ((preds_all["angle_status"] == 1) | (preds_all["position_status"] == 1) |
          (preds_all["clutter_status"] == 1)).astype(int)
    m = metrics(yv, pv); tb = trivial(yv)
    print("derived parking_status (OR of the three predicted attributes)")
    print(f"   macro-F1 {m['macro_f1']:.3f}   balanced acc {m['bal']:.3f}   accuracy {m['acc']:.3f}")
    print(f"   trivial baseline: macro-F1 {tb['macro_f1']:.3f}  accuracy {tb['acc']:.3f}")
    print(f"   gain over trivial: {m['macro_f1']-tb['macro_f1']:+.3f} macro-F1")
    print(f"   confusion  TN {m['tn']}  FP {m['fp']} / FN {m['fn']}  TP {m['tp']}")
    out["parking_status_derived"] = dict(macro_f1=m["macro_f1"], balanced_acc=m["bal"],
                                         accuracy=m["acc"], trivial_macro_f1=tb["macro_f1"],
                                         trivial_accuracy=tb["acc"],
                                         confusion=dict(tn=m["tn"], fp=m["fp"], fn=m["fn"], tp=m["tp"]))
    tag = a.model if not a.weights else pathlib.Path(a.weights).stem
    p = BASE / "data" / "cvat" / ("control_gt_boxes.json" if a.model == "gt"
                                  else f"endtoend_{tag}_conf{a.conf}.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nsaved: {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="data/cvat/batch1")
    ap.add_argument("--model", default="stock", choices=["stock", "custom", "gt"])
    ap.add_argument("--weights", default=None,
                    help="stock checkpoint to evaluate instead of yolov8m.pt "
                         "(e.g. yolov8n.pt); only used with --model stock")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--match-iou", type=float, default=0.5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
