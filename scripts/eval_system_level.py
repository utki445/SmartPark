"""
Smart Park — System-level evaluation over EVERY annotated vehicle.

WHY THIS REPLACES THE OLD "END-TO-END" NUMBERS

scripts/eval_end_to_end.py scores attributes only on vehicles the detector
found and matched -- 896 of 1,114. Vehicles the detector missed were excluded.
That is a legitimate CONDITIONAL metric, but calling it end-to-end was wrong:
for a compliance system a missed motorcycle is a missed decision, not an
absent sample. Reviewer wording: "the resulting attribute macro-F1 is a
conditional classifier score".

This script reports both, and keeps them clearly separated:

  Detection          AP50, AP@[.50:.95], AR, and P/R/F1 over a confidence
                     sweep.
  Coverage           fraction of ground-truth vehicles that receive a matched
                     prediction at all.
  Conditional        attribute macro-F1 on matched detections only -- the old
                     number, correctly labelled.
  Effective recall   correct attribute decisions divided by ALL ground-truth
                     vehicles of that class, so misses count against the
                     system.
  Overall violation  precision / recall / macro-F1 for the derived violation
                     decision over every annotated vehicle, where a missed
                     violating vehicle is a false negative.
  False alarms       detections matching no annotated vehicle that still
                     produce a compliance output.
  Uncertainty        95% confidence intervals from image-clustered bootstrap,
                     because vehicles within an image are not independent.

All model selection stays inside the training folds, and every fold is
grouped by image.

Usage:
    python scripts/eval_system_level.py
    python scripts/eval_system_level.py --weights yolov8s-seg.pt --seg --repeats 10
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

from compliance.instance_features import instance_geometry, mask_orientation  # noqa: E402
from scripts.dataset_ids import image_id, instance_id                         # noqa: E402
from scripts.eval_end_to_end import (                                          # noqa: E402
    ATTRS, fit_logreg, grouped_folds, iou, match, metrics, predict, trivial,
)

COCO_TWO_WHEELER = [1, 3]


# ── detection quality ────────────────────────────────────────────────

def average_precision(scored, n_gt, thr):
    """AP at one IoU threshold, from confidence-ranked detections.

    `scored` is (confidence, is_true_positive) with matching already resolved
    greedily at this threshold, highest IoU first, one prediction per
    ground-truth object.
    """
    if not scored or n_gt == 0:
        return 0.0
    s = sorted(scored, key=lambda x: -x[0])
    tp = np.cumsum([t for _, t in s]).astype(float)
    fp = np.cumsum([1.0 - t for _, t in s])
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    # Monotone envelope, then 101-point interpolation (COCO convention).
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    q = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, q, side="left")
    out = np.where(idx < len(prec), prec[np.clip(idx, 0, len(prec) - 1)], 0.0)
    return float(out.mean())


def detection_report(per_img, conf_sweep):
    rep = {"confidence_sweep": [], "ap": {}}
    n_gt = sum(len(v["gts"]) for v in per_img.values())

    for c in conf_sweep:
        TP = FP = FN = 0
        for v in per_img.values():
            keep = [b for b, s in zip(v["preds"], v["scores"]) if s >= c]
            m = match(keep, v["gts"], 0.50)
            TP += len(m); FP += len(keep) - len(m); FN += len(v["gts"]) - len(m)
        P = TP / (TP + FP) if TP + FP else 0.0
        R = TP / (TP + FN) if TP + FN else 0.0
        rep["confidence_sweep"].append(dict(
            conf=c, tp=TP, fp=FP, fn=FN,
            precision=round(P, 4), recall=round(R, 4),
            f1=round(2 * P * R / (P + R) if P + R else 0.0, 4)))

    for thr in (0.50, 0.75):
        scored = []
        for v in per_img.values():
            m = {pi for pi, _, _ in match(v["preds"], v["gts"], thr)}
            scored += [(s, 1.0 if i in m else 0.0)
                       for i, s in enumerate(v["scores"])]
        rep["ap"][f"AP{int(thr*100)}"] = round(average_precision(scored, n_gt, thr), 4)

    aps, ars = [], []
    for thr in np.arange(0.50, 0.96, 0.05):
        scored, tp_tot = [], 0
        for v in per_img.values():
            m = {pi for pi, _, _ in match(v["preds"], v["gts"], thr)}
            tp_tot += len(m)
            scored += [(s, 1.0 if i in m else 0.0)
                       for i, s in enumerate(v["scores"])]
        aps.append(average_precision(scored, n_gt, thr))
        ars.append(tp_tot / n_gt if n_gt else 0.0)
    rep["ap"]["AP@[.50:.95]"] = round(float(np.mean(aps)), 4)
    rep["ap"]["AR@[.50:.95]"] = round(float(np.mean(ars)), 4)
    rep["ground_truth_instances"] = n_gt
    return rep


# ── repeated grouped cross-validation ────────────────────────────────

def oof_predictions(X, y, groups, folds, repeats, seed):
    """Out-of-fold predictions, averaged over repeated grouped splits.

    Returns the majority decision across repeats (used only for the audit
    trail), the per-repeat macro-F1, and the per-repeat predictions, from which
    the reported mean-over-repeats figures are computed.
    """
    votes = np.zeros((len(y),), np.float64)
    per_repeat, preds = [], []
    for r in range(repeats):
        fold = grouped_folds(groups, folds, seed + r)
        yp = np.zeros_like(y)
        for f in range(folds):
            tr, te = fold != f, fold == f
            if te.sum() == 0 or len(set(y[tr].tolist())) < 2:
                continue
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            pw = float((y[tr] == 0).sum()) / max(1, int((y[tr] == 1).sum()))
            lin = fit_logreg((X[tr] - mu) / sd, y[tr], pos_weight=pw)
            yp[te] = predict(lin, (X[te] - mu) / sd)
        votes += yp
        preds.append(yp.copy())
        per_repeat.append(metrics(y, yp)["macro_f1"])
    final = (votes / repeats >= 0.5).astype(np.int64)
    return final, per_repeat, np.asarray(preds)


# ── image-clustered bootstrap ────────────────────────────────────────

def bootstrap_ci(images, fn, n=2000, seed=0, alpha=0.05):
    """95% CI by resampling IMAGES, not vehicles.

    Vehicles inside one image share background, illumination and pose, so
    resampling vehicles would understate the interval.
    """
    rng = np.random.RandomState(seed)
    imgs = list(images)
    vals = []
    for _ in range(n):
        pick = [imgs[i] for i in rng.randint(0, len(imgs), len(imgs))]
        v = fn(pick)
        if v is not None and np.isfinite(v):
            vals.append(v)
    if not vals:
        return None
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [round(float(lo), 4), round(float(hi), 4)]


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main(a):
    import cv2
    from ultralytics import YOLO

    rows = list(csv.DictReader(io.open(BASE / a.batch / "manifest.csv",
                                      encoding="utf-8-sig")))
    gt = collections.defaultdict(list)
    for r in rows:
        gt[r["image"]].append(r)
    imgd = BASE / a.batch / "images"

    model = YOLO(a.weights)
    print(f"detector: {a.weights}   conf={a.conf}   "
          f"orientation={'mask' if a.seg else 'box proxy'}\n")

    per_img, t0 = {}, time.time()
    for i, (name, recs) in enumerate(sorted(gt.items()), 1):
        img = cv2.imread(str(imgd / name))
        if img is None:
            continue
        H, W = img.shape[:2]
        res = model(img, conf=a.sweep_floor, classes=COCO_TWO_WHEELER,
                    verbose=False)[0]
        preds, scores, angs = [], [], []
        if res.boxes is not None:
            polys = getattr(getattr(res, "masks", None), "xy", None)
            for k, b in enumerate(res.boxes):
                preds.append([float(v) for v in b.xyxy[0].tolist()])
                scores.append(float(b.conf[0]))
                angs.append(mask_orientation(polys[k]) if (a.seg and polys is not None
                                                           and k < len(polys)) else None)
        per_img[name] = dict(preds=preds, scores=scores, angs=angs,
                             gts=[[float(r["x1"]), float(r["y1"]),
                                   float(r["x2"]), float(r["y2"])] for r in recs],
                             recs=recs, W=W, H=H)
        if i % 25 == 0:
            print(f"   {i}/{len(gt)} images ({time.time()-t0:.0f}s)", flush=True)

    out = {"weights": a.weights, "conf": a.conf, "seg": bool(a.seg),
           "match_iou": a.match_iou, "folds": a.folds, "repeats": a.repeats}

    # ---- detection ----
    print("\n" + "=" * 70)
    print("DETECTION QUALITY")
    print("=" * 70)
    print("NOTE: this set's geometry came from yolov8n-seg auto-annotation")
    print("(data/cvat/annotation_provenance.json), so these figures measure")
    print("AGREEMENT WITH THE ANNOTATION TOOL, not accuracy against")
    print("independently drawn ground truth.\n")
    det = detection_report(per_img, a.sweep)
    out["detection"] = det
    for row in det["confidence_sweep"]:
        mark = "  <- serving" if abs(row["conf"] - a.conf) < 1e-9 else ""
        print(f"  conf {row['conf']:<5} P {row['precision']:.4f}  "
              f"R {row['recall']:.4f}  F1 {row['f1']:.4f}{mark}")
    print(f"\n  AP50 {det['ap']['AP50']}   AP75 {det['ap']['AP75']}   "
          f"AP@[.50:.95] {det['ap']['AP@[.50:.95]']}   "
          f"AR@[.50:.95] {det['ap']['AR@[.50:.95]']}")

    # ---- build the evaluation population at the SERVING threshold ----
    for v in per_img.values():
        keep = [i for i, s in enumerate(v["scores"]) if s >= a.conf]
        v["kpreds"] = [v["preds"][i] for i in keep]
        v["kangs"] = [v["angs"][i] for i in keep]
        v["m"] = match(v["kpreds"], v["gts"], a.match_iou)

    Xs, G, inst, L = [], [], [], collections.defaultdict(list)
    for name, v in per_img.items():
        F = instance_geometry(v["kpreds"], v["W"], v["H"],
                              angles=v["kangs"] if a.seg else None,
                              include_box_angle=a.seg)
        for pi, gi, _ in v["m"]:
            Xs.append(F[pi]); G.append(name); inst.append((name, gi))
            for attr, (neg, pos) in ATTRS.items():
                L[attr].append(1 if v["recs"][gi][attr] == pos else 0)
    X = np.asarray(Xs, np.float32); G = np.asarray(G)

    n_gt_total = sum(len(v["gts"]) for v in per_img.values())
    n_matched = len(Xs)
    n_unmatched_det = sum(len(v["kpreds"]) - len(v["m"]) for v in per_img.values())
    coverage = n_matched / n_gt_total

    print("\n" + "=" * 70)
    print("COVERAGE")
    print("=" * 70)
    print(f"  annotated vehicles              {n_gt_total}")
    print(f"  received a matched prediction   {n_matched}  ({coverage:.1%})")
    print(f"  received NO prediction (missed) {n_gt_total - n_matched}")
    print(f"  detections matching no vehicle  {n_unmatched_det}  "
          f"(these still produce compliance output)")
    out["coverage"] = dict(ground_truth=n_gt_total, matched=n_matched,
                           missed=n_gt_total - n_matched,
                           coverage=round(coverage, 4),
                           unmatched_detections=n_unmatched_det)

    # ---- attributes: conditional, then system level ----
    print("\n" + "=" * 70)
    print("ATTRIBUTES — CONDITIONAL vs SYSTEM LEVEL")
    print("=" * 70)
    print(f"  repeated grouped CV: {a.repeats} repeats x {a.folds} folds, "
          f"grouped by image\n")

    # Headline figures are the MEAN over repeats of each repeat's score, with
    # intervals that bootstrap that mean over images. The majority vote across
    # repeats scores an ensemble of `repeats` models and is optimistic; it is
    # kept only for the per-vehicle audit trail below.
    img_idx = collections.defaultdict(list)
    for k, (nm, _) in enumerate(inst):
        img_idx[nm].append(k)

    def idx_of(pick):
        return np.asarray([k for n in pick for k in img_idx.get(n, [])], np.int64)

    pred_by_inst = {}                     # majority vote, audit only
    rep_preds = {}                        # attr -> (repeats, n_matched)
    out["attributes"] = {}
    for attr in ATTRS:
        y = np.asarray(L[attr], np.int64)
        yp, per_rep, P = oof_predictions(X, y, G, a.folds, a.repeats, a.seed)
        rep_preds[attr] = P
        for (nm, gi), p in zip(inst, yp):
            pred_by_inst.setdefault((nm, gi), {})[attr] = int(p)

        t = trivial(y)
        pos_total = sum(1 for v in per_img.values() for r in v["recs"]
                        if r[attr] == ATTRS[attr][1])

        def cond_f1(pick, y=y, P=P):
            ix = idx_of(pick)
            if len(ix) == 0 or len(set(y[ix].tolist())) < 2:
                return None
            return float(np.mean([metrics(y[ix], p[ix])["macro_f1"] for p in P]))

        mean_f1 = float(np.mean(per_rep))
        eff = float(np.mean([int(((p == 1) & (y == 1)).sum()) / pos_total for p in P])) if pos_total else 0.0
        cond_rec = float(np.mean([metrics(y, p)["r1"] for p in P]))
        ci = bootstrap_ci(list(per_img), cond_f1, n=a.boot, seed=a.seed)
        out["attributes"][attr] = dict(
            conditional_macro_f1=round(mean_f1, 4),
            conditional_macro_f1_ci95=ci,
            across_repeat_sd=round(float(np.std(per_rep)), 4),
            conditional_macro_f1_majority_vote=round(metrics(y, yp)["macro_f1"], 4),
            trivial_macro_f1=round(t["macro_f1"], 4),
            positives_matched=int(y.sum()), matched=int(len(y)),
            positives_all_gt=pos_total,
            effective_recall_all_gt=round(eff, 4),
            conditional_recall=round(cond_rec, 4))
        print(f"{attr}")
        print(f"   conditional macro-F1   {mean_f1:.4f}   95% CI {ci}   "
              f"(repeat sd {np.std(per_rep):.4f}; majority vote {metrics(y, yp)['macro_f1']:.4f})")
        print(f"   trivial baseline       {t['macro_f1']:.4f}")
        print(f"   EFFECTIVE recall       {eff:.4f}  on all {pos_total} annotated positives\n")

    # ---- derived violation decision over EVERY annotated vehicle ----
    print("=" * 70)
    print("OVERALL VIOLATION DECISION — ALL ANNOTATED VEHICLES")
    print("=" * 70)
    print("  A violating vehicle the detector never found counts as a false")
    print("  negative. Every detection matching no annotated vehicle counts as")
    print("  a false alarm, whatever it would have been classified as -- the")
    print("  conservative choice, since no label exists to score it against.\n")

    pos_of = {key: k for k, key in enumerate(inst)}

    def system_counts(pick, pred_of):
        """Confusion counts over every annotated vehicle in `pick`.
        pred_of(name, gi) -> bool for a matched vehicle."""
        tp = fp = fn = tn = miss_fn = 0
        for nm in pick:
            v = per_img[nm]
            matched_gi = {gi for _, gi, _ in v["m"]}
            for gi, rec in enumerate(v["recs"]):
                truth = rec["parking_status"] == "violation"
                if gi not in matched_gi:
                    if truth:
                        fn += 1; miss_fn += 1
                    continue
                pred = pred_of(nm, gi)
                if truth and pred:
                    tp += 1
                elif truth and not pred:
                    fn += 1
                elif (not truth) and pred:
                    fp += 1
                else:
                    tn += 1
            fp += len(v["kpreds"]) - len(v["m"])        # false alarms
        return tp, fp, fn, tn, miss_fn

    def rep_pred(r):
        return lambda nm, gi: any(rep_preds[k][r][pos_of[(nm, gi)]] for k in ATTRS)

    def summary(c):
        P_, R_, F_ = prf(c[0], c[1], c[2])
        f0 = prf(c[3], c[2], c[1])[2]
        return P_, R_, (F_ + f0) / 2

    def mean_system(pick, which):
        vals = [summary(system_counts(pick, rep_pred(r)))[which] for r in range(a.repeats)]
        return float(np.mean(vals))

    allimg = list(per_img)
    P = mean_system(allimg, 0); R = mean_system(allimg, 1); macro = mean_system(allimg, 2)
    ci_f = bootstrap_ci(allimg, lambda pk: mean_system(pk, 2), n=a.boot, seed=a.seed)
    ci_r = bootstrap_ci(allimg, lambda pk: mean_system(pk, 1), n=a.boot, seed=a.seed)

    # Majority-vote decision, for the per-vehicle audit trail.
    tp, fp, fn, tn, miss_fn = system_counts(allimg, lambda nm, gi: any(pred_by_inst[(nm, gi)][k] for k in ATTRS))
    vP, vR, vF = summary((tp, fp, fn, tn))

    print(f"  precision   {P:.4f}   (mean over {a.repeats} repeats)")
    print(f"  recall      {R:.4f}   95% CI {ci_r}")
    print(f"  macro-F1    {macro:.4f}   95% CI {ci_f}")
    print(f"  majority-vote decision (audit): macro-F1 {vF:.4f}  TP {tp}  FP {fp}  FN {fn}  TN {tn}")
    print(f"  of the {fn} false negatives, {miss_fn} are vehicles the detector never detected")

    out["overall_violation_all_gt"] = dict(
        precision=round(P, 4), recall=round(R, 4), recall_ci95=ci_r,
        macro_f1=round(macro, 4), macro_f1_ci95=ci_f,
        aggregation="mean over repeats; intervals bootstrap the mean over images",
        majority_vote_decision=dict(precision=round(vP, 4), recall=round(vR, 4), macro_f1=round(vF, 4),
                                    tp=tp, fp=fp, fn=fn, tn=tn),
        false_negatives_from_missed_detections=miss_fn)

    # ---- per-vehicle audit trail, keyed by immutable IDs ----
    # One row per annotated vehicle and one per unmatched detection, so every
    # count above can be traced to individual records. The confusion counts
    # are recomputed from these rows and must agree exactly.
    audit = []
    for nm, v in sorted(per_img.items()):
        by_gi = {gi: (pi, iou_) for pi, gi, iou_ in v["m"]}
        for gi, rec in enumerate(v["recs"]):
            truth = rec["parking_status"] == "violation"
            row = dict(record_type="annotated_vehicle",
                       record_id=instance_id(nm, rec["object_id"]), image_id=image_id(nm),
                       detected=int(gi in by_gi), match_iou="", detection_conf="",
                       truth_violation=int(truth))
            for attr in ATTRS:
                row[f"truth_{attr}"] = rec[attr]
                row[f"pred_{attr}"] = ""
            if gi in by_gi:
                pi, iou_ = by_gi[gi]
                row["match_iou"] = round(float(iou_), 4)
                row["detection_conf"] = round(v["scores"][[i for i, s in enumerate(v["scores"]) if s >= a.conf][pi]], 4)
                pr = pred_by_inst[(nm, gi)]
                for attr, (neg, pos) in ATTRS.items():
                    row[f"pred_{attr}"] = pos if pr[attr] else neg
                pred = any(pr[k] for k in ATTRS)
                row["pred_violation"] = int(pred)
                row["outcome"] = ("TP" if pred else "FN") if truth else ("FP" if pred else "TN")
            else:
                row["pred_violation"] = ""
                row["outcome"] = "FN_missed_detection" if truth else "TN_not_detected"
            audit.append(row)
        kept = [i for i, s in enumerate(v["scores"]) if s >= a.conf]
        matched_pi = {pi for pi, _, _ in v["m"]}
        for pi in range(len(v["kpreds"])):
            if pi in matched_pi:
                continue
            row = dict(record_type="unmatched_detection",
                       record_id=f"{image_id(nm)}_det{pi + 1:03d}", image_id=image_id(nm),
                       detected=1, match_iou="", detection_conf=round(v["scores"][kept[pi]], 4),
                       truth_violation="", pred_violation="", outcome="FP_unmatched_detection")
            for attr in ATTRS:
                row[f"truth_{attr}"] = ""; row[f"pred_{attr}"] = ""
            audit.append(row)
    cnt = collections.Counter(r["outcome"] for r in audit)
    assert cnt["TP"] == tp and cnt["FP"] + cnt["FP_unmatched_detection"] == fp, cnt
    assert cnt["FN"] + cnt["FN_missed_detection"] == fn and cnt["TN"] == tn, cnt
    assert cnt["FN_missed_detection"] == miss_fn, cnt
    ap_ = BASE / "data" / "cvat" / "system_level_records.csv"
    with open(ap_, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(audit[0].keys()))
        w.writeheader(); w.writerows(audit)
    out["audit_records"] = dict(file=str(ap_.relative_to(BASE)).replace("\\", "/"),
                                rows=len(audit), outcome_counts=dict(cnt),
                                note="TN_not_detected vehicles receive no decision and are "
                                     "excluded from the confusion counts, like missed compliant vehicles")
    print(f"\n  audit trail: {len(audit)} records -> {ap_.name}  {dict(cnt)}")

    # Conditional comparison, so the gap between the two is explicit.
    def cond_counts(r):
        c = [0, 0, 0, 0]
        for nm, v in per_img.items():
            for _, gi, _ in v["m"]:
                truth = v["recs"][gi]["parking_status"] == "violation"
                pred = rep_pred(r)(nm, gi)
                c[0] += truth and pred; c[1] += (not truth) and pred
                c[2] += truth and not pred; c[3] += (not truth) and not pred
        return c
    cs = [summary(cond_counts(r)) for r in range(a.repeats)]
    cP, cR, cM = (float(np.mean([x[i] for x in cs])) for i in range(3))
    print(f"\n  for comparison, the same decision scored ONLY on matched")
    print(f"  detections: macro-F1 {cM:.4f}, recall {cR:.4f} (mean over repeats)")
    out["overall_violation_conditional"] = dict(
        precision=round(cP, 4), recall=round(cR, 4), macro_f1=round(cM, 4),
        aggregation="mean over repeats")

    p = BASE / "data" / "cvat" / "system_level.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nsaved: {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="data/cvat/batch1")
    ap.add_argument("--weights", default="yolov8s-seg.pt")
    ap.add_argument("--seg", action="store_true", default=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--sweep-floor", type=float, default=0.05)
    ap.add_argument("--sweep", nargs="+", type=float,
                    default=[0.10, 0.15, 0.20, 0.25, 0.35, 0.50])
    ap.add_argument("--match-iou", type=float, default=0.5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
