"""
Smart Park — Controlled ablation: what actually destroys clutter_status?

THE PROBLEM WITH THE EARLIER CONTROL

The previous control compared ground-truth boxes (clutter 0.950) against
detector boxes (0.538) and concluded that missed detections were the cause.
That comparison changes at least three things at once:

    1. neighbours go missing,
    2. box coordinates acquire localisation noise,
    3. the set of evaluated vehicles changes, because only matched vehicles
       can be scored.

So it implicates missing neighbours; it does not isolate them. Reviewer
wording: "GT-versus-detector comparison changes missingness, localization and
possibly sample composition together."

THE DESIGN HERE

The FOCAL POPULATION is held identical across every condition: the vehicles
the detector matched. Only the neighbourhood each focal vehicle sees changes.
Folds are frozen across conditions, so fold composition cannot drift either.

    A  complete        exact ground-truth coordinates, every vehicle present
    B  jitter only     every vehicle present, coordinates perturbed by the
                       detector's own empirical localisation error
    C  missingness     exact coordinates, but exactly the vehicles the
                       detector failed to find are removed
    D  real detector   actual detector boxes

A->B isolates localisation. A->C isolates missing neighbours. A->D is the
combined real-world effect. Because the focal vehicles and folds are fixed,
the differences are attributable to the manipulated factor.

SAME-SIZE RANDOM REMOVAL

Is the detector's particular set of misses more damaging than losing the same
number of vehicles at random? In each image, as many vehicles as the detector
missed there are hidden as neighbours, drawn at random from ALL vehicles in
the image, repeated many times; condition C is compared against that
distribution.

THINNING CURVE

A random fraction of ALL vehicles in each image is hidden as neighbours at a
range of retention rates, focal vehicles always evaluated, repeated many times
per rate: the dose-response between neighbourhood completeness and each
attribute. One level (80.6%) matches the detector's overall retention.

Correction (20 Oct 2026): the earlier version thinned only the vehicles the
detector had missed, so its "80% retention" removed 20% of the misses -- under
4% of all vehicles -- not 20% of the scene. The comparison drawn from it
("random loss of the same magnitude costs about a fifth as much") compared two
different amounts of removal. Neighbourhoods are now built per focal vehicle,
so removal sets may include other focal vehicles without changing who is
evaluated, and both analyses above remove from all vehicles.

Usage:
    python scripts/eval_controlled_ablation.py
    python scripts/eval_controlled_ablation.py --thin-repeats 100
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
from scripts.eval_end_to_end import (                                          # noqa: E402
    ATTRS, fit_logreg, grouped_folds, match, metrics, predict, trivial,
)

COCO_TWO_WHEELER = [1, 3]


def cv_score(X, y, fold, folds):
    """Grouped CV with a FROZEN fold assignment shared across conditions."""
    yp = np.zeros_like(y)
    for f in range(folds):
        tr, te = fold != f, fold == f
        if te.sum() == 0 or len(set(y[tr].tolist())) < 2:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        pw = float((y[tr] == 0).sum()) / max(1, int((y[tr] == 1).sum()))
        lin = fit_logreg((X[tr] - mu) / sd, y[tr], pos_weight=pw)
        yp[te] = predict(lin, (X[te] - mu) / sd)
    return metrics(y, yp)["macro_f1"]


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
    print(f"detector: {a.weights}  conf={a.conf}  "
          f"orientation={'mask' if a.seg else 'box proxy'}\n")

    frames, errs = [], []
    for i, (name, recs) in enumerate(sorted(gt.items()), 1):
        img = cv2.imread(str(imgd / name))
        if img is None:
            continue
        H, W = img.shape[:2]
        res = model(img, conf=a.conf, classes=COCO_TWO_WHEELER, verbose=False)[0]
        preds, angs = [], []
        if res.boxes is not None:
            polys = getattr(getattr(res, "masks", None), "xy", None)
            for k, b in enumerate(res.boxes):
                preds.append([float(v) for v in b.xyxy[0].tolist()])
                angs.append(mask_orientation(polys[k]) if (a.seg and polys is not None
                                                           and k < len(polys)) else None)
        gts = [[float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])]
               for r in recs]
        m = match(preds, gts, a.match_iou)

        # Empirical localisation error, scaled by object size so it can be
        # resampled onto boxes of any size.
        for pi, gi, _ in m:
            g, p = gts[gi], preds[pi]
            gw = max(g[2] - g[0], 1.0); gh = max(g[3] - g[1], 1.0)
            errs.append([(p[0]-g[0])/gw, (p[1]-g[1])/gh,
                         (p[2]-g[2])/gw, (p[3]-g[3])/gh])

        frames.append(dict(name=name, W=W, H=H, gts=gts, recs=recs,
                           preds=preds, angs=angs, m=m,
                           matched_gi=[gi for _, gi, _ in m],
                           matched_pi=[pi for pi, _, _ in m]))
        if i % 25 == 0:
            print(f"   {i}/{len(gt)} images", flush=True)

    E = np.asarray(errs, np.float32)
    n_focal = sum(len(f["matched_gi"]) for f in frames)
    n_gt = sum(len(f["gts"]) for f in frames)
    print(f"\nfocal population (identical in every condition): {n_focal} vehicles")
    print(f"total annotated: {n_gt}   removed in condition C: {n_gt - n_focal}")
    print(f"localisation error sampled from {len(E)} matched pairs; "
          f"median |dx1| = {np.median(np.abs(E[:,0])):.4f} of box width\n")

    # ---- neighbourhood construction ------------------------------------
    # The focal population (vehicles the detector matched) and the folds are
    # fixed. Each condition only changes which OTHER vehicles a focal vehicle
    # sees. Features of vehicle v depend only on v and the set it is computed
    # with, so v's features under removal set R are those of v computed over
    # {v} + (vehicles not in R). That lets any removal set be applied --
    # including ones containing other focal vehicles -- without changing who
    # is evaluated.

    def gt_boxes(fr, rs=None):
        if rs is None:
            return [list(g) for g in fr["gts"]]
        out_ = []
        for g in fr["gts"]:
            gw = max(g[2] - g[0], 1.0); gh = max(g[3] - g[1], 1.0)
            d = E[rs.randint(0, len(E))]
            out_.append([g[0] + d[0] * gw, g[1] + d[1] * gh, g[2] + d[2] * gw, g[3] + d[3] * gh])
        return out_

    def build(removed_of=None, jitter_rs=None, real=False):
        """Feature rows for every focal vehicle.

        removed_of(fr) -> set of GT indices hidden as neighbours in frame fr.
        jitter_rs: perturb GT coordinates with the detector's empirical error.
        real: use the detector's own boxes (condition D).
        """
        Xs, G, L, I = [], [], collections.defaultdict(list), []
        for fr in frames:
            focal = fr["matched_gi"]
            if not focal:
                continue
            if real:
                F = instance_geometry(fr["preds"], fr["W"], fr["H"], angles=fr["angs"] if a.seg else None,
                                      include_box_angle=a.seg)
                rows_ = {gi: F[pi] for pi, gi, _ in fr["m"]}
            else:
                boxes = gt_boxes(fr, jitter_rs)
                R = removed_of(fr) if removed_of else set()
                keep = [i for i in range(len(boxes)) if i not in R]
                F = instance_geometry([boxes[i] for i in keep], fr["W"], fr["H"])
                at = {i: k for k, i in enumerate(keep)}
                rows_ = {}
                for gi in focal:
                    if gi in at:
                        rows_[gi] = F[at[gi]]
                    else:      # focal vehicle hidden from others, but still present itself
                        sub = sorted(keep + [gi])
                        Fv = instance_geometry([boxes[i] for i in sub], fr["W"], fr["H"])
                        rows_[gi] = Fv[sub.index(gi)]
            for gi in focal:
                Xs.append(rows_[gi]); G.append(fr["name"]); I.append((fr["name"], gi))
                for attr, (neg, p_) in ATTRS.items():
                    L[attr].append(1 if fr["recs"][gi][attr] == p_ else 0)
        return np.asarray(Xs, np.float32), np.asarray(G), {k: np.asarray(v, np.int64) for k, v in L.items()}, I

    def cv_predict(X, y, fold):
        yp = np.zeros_like(y)
        for f in range(a.folds):
            tr, te = fold != f, fold == f
            if te.sum() == 0 or len(set(y[tr].tolist())) < 2:
                continue
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            pw = float((y[tr] == 0).sum()) / max(1, int((y[tr] == 1).sum()))
            lin = fit_logreg((X[tr] - mu) / sd, y[tr], pos_weight=pw)
            yp[te] = predict(lin, (X[te] - mu) / sd)
        return yp

    mf1 = lambda y, p: metrics(y, p)["macro_f1"]

    X0, G0, L0, I0 = build()
    fold = grouped_folds(G0, a.folds, a.seed)
    uniq = np.array(sorted(set(G0)))
    pos_img = {g: np.where(G0 == g)[0] for g in uniq}
    brs = np.random.RandomState(a.seed)
    boot_idx = [np.concatenate([pos_img[g] for g in brs.choice(uniq, len(uniq), replace=True)])
                for _ in range(a.boot)]

    def ci(fn):
        v = np.array([fn(ix) for ix in boot_idx])
        return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]

    def run(reps, make):
        """Out-of-fold predictions per attribute for each repetition of a condition.

        Stochastic conditions (localisation noise) are summarised by the MEAN
        score over repetitions, never by a vote: a vote over many independent
        noise draws averages the noise away, which is not what a deployed
        detector -- one noisy realisation -- experiences."""
        preds = collections.defaultdict(list)
        for r in range(reps):
            X, G, L, I = make(r)
            assert I == I0, "focal population changed between conditions"
            for attr in ATTRS:
                preds[attr].append(cv_predict(X, L[attr], fold))
        return preds

    def mean_score(y, P, ix=None):
        """Mean macro-F1 over repetitions, optionally on a bootstrap index."""
        if ix is None:
            return float(np.mean([mf1(y, p) for p in P]))
        return float(np.mean([mf1(y[ix], p[ix]) for p in P]))

    out = {"weights": a.weights, "conf": a.conf, "seg": bool(a.seg),
           "focal_population": int(n_focal), "annotated_total": int(n_gt),
           "folds_frozen": True, "bootstrap": a.boot, "conditions": {}}

    print("=" * 78)
    print("CONTROLLED CONDITIONS - identical focal vehicles, frozen folds, 95% image-clustered CIs")
    print("=" * 78)
    missed = {fr["name"]: set(range(len(fr["gts"]))) - set(fr["matched_gi"]) for fr in frames}
    conds = [
        ("complete", "A  complete annotated geometry", 1, lambda r: build()),
        ("jitter", "B  localisation noise only", a.jitter_repeats,
         lambda r: build(jitter_rs=np.random.RandomState(a.seed + 1000 + r))),
        ("missing", "C  the detector's misses hidden", 1, lambda r: build(removed_of=lambda fr: missed[fr["name"]])),
        ("real", "D  real detector output", 1, lambda r: build(real=True)),
    ]
    preds = {}
    for key, label, reps, make in conds:
        P = run(reps, make)
        preds[key] = P
        out["conditions"][key] = {
            attr: dict(macro_f1=round(mean_score(L0[attr], P[attr]), 4),
                       ci95=ci(lambda ix, at=attr, P=P: mean_score(L0[at], P[at], ix)),
                       repeats=reps, aggregation="mean over repetitions",
                       sd_over_repeats=round(float(np.std([mf1(L0[attr], p) for p in P[attr]])), 4))
            for attr in ATTRS}
        print(f"{label:<36}" + "".join(
            f"{out['conditions'][key][k]['macro_f1']:>9.4f} [{out['conditions'][key][k]['ci95'][0]:.3f},"
            f"{out['conditions'][key][k]['ci95'][1]:.3f}]" for k in ATTRS))

    out["differences_from_A"] = {}
    for key in ("jitter", "missing", "real"):
        out["differences_from_A"][key] = {
            attr: dict(difference=round(mean_score(L0[attr], preds[key][attr])
                                        - mean_score(L0[attr], preds["complete"][attr]), 4),
                       ci95=ci(lambda ix, at=attr, k=key: mean_score(L0[at], preds[k][at], ix)
                               - mean_score(L0[at], preds["complete"][at], ix)))
            for attr in ATTRS}
    tot = out["differences_from_A"]["real"]["clutter_status"]["difference"]
    if tot < 0:
        out["clutter_share_of_A_to_D"] = {
            "localisation (A->B)": round(out["differences_from_A"]["jitter"]["clutter_status"]["difference"] / tot, 3),
            "missing neighbours (A->C)": round(out["differences_from_A"]["missing"]["clutter_status"]["difference"] / tot, 3)}
    print("\nchange from A (paired, 95% CI):")
    for key in ("jitter", "missing", "real"):
        print(f"  {key:<34}" + "".join(
            f"{out['differences_from_A'][key][k]['difference']:>+9.4f} [{out['differences_from_A'][key][k]['ci95'][0]:+.3f},"
            f"{out['differences_from_A'][key][k]['ci95'][1]:+.3f}]" for k in ATTRS))
    print(f"  clutter shares of the A->D drop: {out.get('clutter_share_of_A_to_D')}")

    # ---- are the detector's misses worse than a random set of the same size? ----
    # Per image, hide as many vehicles as the detector missed there, drawn at
    # random from ALL vehicles in the image. Focal vehicles stay evaluated.
    print("\n" + "=" * 78)
    print(f"SAME-SIZE RANDOM REMOVAL - {a.random_repeats} repetitions")
    print("=" * 78)
    rand_scores = collections.defaultdict(list)
    for r in range(a.random_repeats):
        rs = np.random.RandomState(a.seed + 5000 + r)
        hide = {fr["name"]: set(int(x) for x in rs.choice(len(fr["gts"]), len(missed[fr["name"]]), replace=False))
                for fr in frames}
        X, G, L, I = build(removed_of=lambda fr: hide[fr["name"]])
        for attr in ATTRS:
            rand_scores[attr].append(mf1(L[attr], cv_predict(X, L[attr], fold)))
    out["same_size_random_removal"] = {}
    for attr in ATTRS:
        v = np.array(rand_scores[attr])
        c = out["conditions"]["missing"][attr]["macro_f1"]
        out["same_size_random_removal"][attr] = dict(
            mean=round(float(v.mean()), 4), sd=round(float(v.std()), 4),
            range95=[round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)],
            detector_misses=c,
            fraction_of_random_at_or_below_detector_misses=round(float((v <= c).mean()), 4),
            repeats=int(len(v)))
        o = out["same_size_random_removal"][attr]
        print(f"  {attr:<16} random {o['mean']:.4f} (95% of repeats in [{o['range95'][0]:.4f}, {o['range95'][1]:.4f}])"
              f"   detector's misses {c:.4f}   share of random <= misses: {o['fraction_of_random_at_or_below_detector_misses']}")

    # ---- dose-response: hide a random fraction of ALL vehicles ----
    print("\n" + "=" * 78)
    print(f"THINNING CURVE - random fraction of all vehicles hidden, {a.thin_repeats} repeats per level")
    print("=" * 78)
    n_all = sum(len(fr["gts"]) for fr in frames)
    print(f"  (the detector hides {n_all - n_focal} of {n_all} = {(n_all - n_focal) / n_all:.1%})")
    curve, t0 = [], time.time()
    for retain in a.thin_levels:
        acc = collections.defaultdict(list)
        for r in range(a.thin_repeats):
            rs = np.random.RandomState(a.seed + 7000 + r)
            hide = {fr["name"]: set(int(x) for x in rs.choice(len(fr["gts"]),
                                                              int(round(len(fr["gts"]) * (1 - retain))),
                                                              replace=False))
                    for fr in frames}
            X, G, L, I = build(removed_of=lambda fr: hide[fr["name"]])
            for attr in ATTRS:
                acc[attr].append(mf1(L[attr], cv_predict(X, L[attr], fold)))
        row = {attr: dict(mean=round(float(np.mean(v)), 4), sd=round(float(np.std(v)), 4),
                          range95=[round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)])
               for attr, v in acc.items()}
        curve.append({"retain_fraction_of_all_vehicles": retain, **row})
        print(f"  {retain:>5.0%} retained " + "".join(f"{row[k]['mean']:>10.4f}" for k in ATTRS), flush=True)
    out["thinning_curve"] = curve
    out["thinning_curve_definition"] = ("per image, round((1 - retain) * n) vehicles drawn uniformly from all "
                                        "annotated vehicles are hidden as neighbours; focal vehicles stay evaluated")
    print(f"\n({time.time() - t0:.0f}s)")

    p = BASE / "data" / "cvat" / "controlled_ablation.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"saved: {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="data/cvat/batch1")
    ap.add_argument("--weights", default="yolov8s-seg.pt")
    # Orientation must be held CONSTANT across conditions or the angle row is
    # confounded: ground-truth boxes carry no mask, so mixing a mask-derived
    # angle into condition D alone would compare representation and
    # neighbourhood at the same time. --no-seg puts every condition on the box
    # proxy, which is the clean comparison; orientation itself is studied
    # separately by scripts/eval_seg_orientation.py.
    ap.add_argument("--seg", action="store_true", default=True)
    ap.add_argument("--no-seg", dest="seg", action="store_false")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--match-iou", type=float, default=0.5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--jitter-repeats", type=int, default=20)
    ap.add_argument("--thin-repeats", type=int, default=100)
    ap.add_argument("--random-repeats", type=int, default=100)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--thin-levels", nargs="+", type=float,
                    default=[1.0, 0.9, 0.806, 0.7, 0.6, 0.5, 0.3])
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
