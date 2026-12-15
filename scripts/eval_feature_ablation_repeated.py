"""
Smart Park — Repeated, nested feature-family ablation with uncertainty.

Replaces the single-split ablation of train_attribute_probe.py as the evidence
for objective O3. Same features, same classifier, same fold function; what
changes is the protocol:

  * 10 repeats x 5 folds, grouped by image, using the fold assignment of the
    system-level experiment (grouped_folds with seed 42 + r), so every vehicle
    of an image stays in one fold.
  * Standardisation is fitted on the training fold only. The original probe
    standardised over the whole dataset, a minor leak.
  * Nested selection. In each outer training set an inner 5-fold grouped CV
    chooses the feature family; only that family is then fitted and scored on
    the outer test fold. This replaces the "upper bound" of the original
    table, which picked the best family on the same folds that scored it.
  * Uncertainty. The reported macro-F1 is the mean over the ten repeats of
    the out-of-fold score; 95% confidence intervals bootstrap that mean over
    2,000 replicates that resample whole images, and paired differences between
    families are bootstrapped on the same resampled images. (A majority vote
    across repeats would score an ensemble of ten models and is optimistic; it
    is recorded for the per-vehicle audit file only.)

Every vehicle's out-of-fold predictions are written keyed by instance_id, so
each reported number can be audited back to individual vehicles.

Usage:
    python scripts/eval_feature_ablation_repeated.py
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
sys.path.insert(0, str(BASE / "scripts"))

from scripts.train_attribute_probe import (  # noqa: E402
    binary_metrics, extract_features, fit_logreg, geometric_features, grouped_folds, predict,
)
from dataset_ids import instance_id  # noqa: E402

ATTRS = {"angle_status": "wrong_angle", "position_status": "outside", "clutter_status": "yes"}
FAMILIES = ("cnn", "geom", "cnn+geom")


def standardise(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    return (Xtr - mu) / sd, (Xte - mu) / sd


def fit_predict(X, y, tr, te):
    """Fit on boolean mask tr, predict on te; class weight w+ = N- / N+ (Eq. 4)."""
    Xtr, Xte = standardise(X[tr], X[te])
    npos = int(y[tr].sum())
    pw = (int(tr.sum()) - npos) / max(1, npos)
    lin = fit_logreg(Xtr, y[tr].astype(np.float32), pos_weight=pw)
    return predict(lin, Xte)[0]


def macro_f1(y, p):
    return binary_metrics(y, p)["macro_f1"]


def mean_over_repeats(y, P, ix=None):
    """Mean macro-F1 over repeats; P is (repeats, n) out-of-fold predictions."""
    if ix is None:
        return float(np.mean([macro_f1(y, p) for p in P]))
    return float(np.mean([macro_f1(y[ix], p[ix]) for p in P]))


def cv_predictions(X, y, groups, k, seed):
    """Out-of-fold predictions for one grouped k-fold assignment."""
    folds = grouped_folds(groups, k, seed)
    out = np.zeros(len(y), int)
    for f in range(k):
        tr, te = folds != f, folds == f
        out[te] = fit_predict(X, y, tr, te)
    return out


def bootstrap(images, groups, fn, n, seed):
    """Image-clustered bootstrap of a statistic fn(index_array)."""
    rng = np.random.RandomState(seed)
    uniq = np.array(sorted(set(groups)))
    pos = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([pos[g] for g in pick])
        vals.append(fn(idx))
    vals = np.array(vals)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main(a):
    t0 = time.time()
    batch = BASE / a.batch
    manifest = batch / "manifest.csv"
    rows_all = list(csv.DictReader(io.open(manifest, encoding="utf-8-sig")))

    cache = BASE / "build" / f"cnn_features_m{a.margin}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        Xc, keys = z["X"], [tuple(k) for k in z["keys"]]
        print(f"loaded cached appearance features {Xc.shape}")
    else:
        print("extracting frozen ResNet-18 features ...")
        Xc, rows = extract_features(manifest, batch / "images", a.margin)
        keys = [(r["image"], r["object_id"]) for r in rows]
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=Xc, keys=np.array(keys))
    Xg_all = geometric_features(manifest, batch / "labels")
    pos_all = {(r["image"], r["object_id"]): i for i, r in enumerate(rows_all)}
    order = [pos_all[k] for k in keys]
    rows = [rows_all[i] for i in order]
    Xg = Xg_all[order]
    feats = {"cnn": Xc.astype(np.float32), "geom": Xg.astype(np.float32),
             "cnn+geom": np.concatenate([Xc, Xg], 1).astype(np.float32)}
    groups = np.array([r["image"] for r in rows])
    ids = [instance_id(r["image"], r["object_id"]) for r in rows]
    print(f"{len(rows)} vehicles, {len(set(groups))} images; "
          f"{a.repeats} repeats x {a.folds} folds, nested inner {a.inner} folds\n")

    out = {"protocol": dict(repeats=a.repeats, folds=a.folds, inner_folds=a.inner, seed=a.seed,
                            bootstrap=a.boot, margin=a.margin,
                            fold_function="train_attribute_probe.grouped_folds(groups, k, seed + r)",
                            standardisation="fitted on the training fold only"),
           "instances": len(rows), "images": int(len(set(groups))), "attributes": {}}
    votes, oof_all = {}, {}

    for attr, posv in ATTRS.items():
        y = np.array([1 if r[attr] == posv else 0 for r in rows])
        per_rep = {f: [] for f in FAMILIES + ("nested",)}
        oof = {f: np.zeros((a.repeats, len(y)), int) for f in FAMILIES + ("nested",)}
        chosen = collections.Counter()
        for rep in range(a.repeats):
            seed = a.seed + rep
            folds = grouped_folds(groups, a.folds, seed)
            for f in FAMILIES:
                for k in range(a.folds):
                    tr, te = folds != k, folds == k
                    oof[f][rep, te] = fit_predict(feats[f], y, tr, te)
                per_rep[f].append(macro_f1(y, oof[f][rep]))
            # nested: choose the family inside each outer training set
            for k in range(a.folds):
                tr_idx, te_idx = np.where(folds != k)[0], np.where(folds == k)[0]
                inner_scores = {}
                for f in FAMILIES:
                    p = cv_predictions(feats[f][tr_idx], y[tr_idx], groups[tr_idx], a.inner,
                                       seed + 1000)
                    inner_scores[f] = macro_f1(y[tr_idx], p)
                best = max(FAMILIES, key=lambda f: inner_scores[f])
                chosen[best] += 1
                trm = np.zeros(len(y), bool); trm[tr_idx] = True
                oof["nested"][rep, te_idx] = fit_predict(feats[best], y, trm, ~trm)
            per_rep["nested"].append(macro_f1(y, oof["nested"][rep]))
            print(f"  {attr:<16} repeat {rep + 1:>2}/{a.repeats}  " +
                  "  ".join(f"{f} {per_rep[f][-1]:.3f}" for f in per_rep) +
                  f"   ({time.time() - t0:.0f}s)", flush=True)

        oof_all[attr] = oof
        vote = {f: (oof[f].mean(0) >= 0.5).astype(int) for f in oof}
        votes[attr] = vote
        maj = 1 if y.mean() >= 0.5 else 0
        res = {"positives": int(y.sum()), "trivial_macro_f1": macro_f1(y, np.full_like(y, maj)),
               "nested_family_choices": dict(chosen), "families": {}, "paired_differences": {}}
        for f in oof:
            res["families"][f] = dict(
                macro_f1=mean_over_repeats(y, oof[f]),
                macro_f1_ci95=bootstrap(None, groups, lambda i, f=f: mean_over_repeats(y, oof[f], i),
                                        a.boot, a.seed),
                macro_f1_sd_over_repeats=float(np.std(per_rep[f])),
                macro_f1_majority_vote=macro_f1(y, vote[f]))
        for f1, f2 in (("geom", "cnn"), ("cnn+geom", "cnn"), ("cnn+geom", "geom")):
            d = mean_over_repeats(y, oof[f1]) - mean_over_repeats(y, oof[f2])
            ci = bootstrap(None, groups, lambda i: mean_over_repeats(y, oof[f1], i)
                           - mean_over_repeats(y, oof[f2], i), a.boot, a.seed)
            res["paired_differences"][f"{f1} - {f2}"] = dict(difference=float(d), ci95=ci,
                                                             excludes_zero=bool(ci[0] > 0 or ci[1] < 0))
        out["attributes"][attr] = res

    # derived parking_status: OR of the three predicted attributes, per repeat
    yv = np.array([1 if r["parking_status"] == "violation" else 0 for r in rows])
    der = {}
    for f in FAMILIES + ("nested",):
        pv = np.zeros((a.repeats, len(yv)), int)
        for attr in ATTRS:
            pv |= oof_all[attr][f]
        der[f] = dict(macro_f1=mean_over_repeats(yv, pv),
                      macro_f1_ci95=bootstrap(None, groups, lambda i, pv=pv: mean_over_repeats(yv, pv, i),
                                              a.boot, a.seed))
    out["parking_status_derived"] = der
    out["parking_status_trivial_macro_f1"] = macro_f1(yv, np.ones_like(yv))
    out["protocol"]["aggregation"] = ("macro-F1 is the mean over repeats of the out-of-fold score; "
                                      "intervals bootstrap that mean over images. The majority vote "
                                      "across repeats is recorded for audit only: it scores an ensemble "
                                      "and is optimistic.")

    res_path = BASE / "data" / "cvat" / "feature_ablation_repeated.json"
    res_path.write_text(json.dumps(out, indent=2))
    pred_path = BASE / "data" / "cvat" / "feature_ablation_predictions.csv"
    with open(pred_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["instance_id"] + [f"{a_}_{f}_majority_vote" for a_ in ATTRS for f in FAMILIES + ("nested",)])
        for i, iid in enumerate(ids):
            w.writerow([iid] + [int(votes[a_][f][i]) for a_ in ATTRS for f in FAMILIES + ("nested",)])

    print("\nmacro-F1 (mean over repeats, 95% image-clustered CI)   [sd over repeats; majority vote]")
    for attr, res in out["attributes"].items():
        print(f"\n{attr}  trivial {res['trivial_macro_f1']:.3f}   nested choices {res['nested_family_choices']}")
        for f, v in res["families"].items():
            ci = v["macro_f1_ci95"]
            print(f"   {f:<9} {v['macro_f1']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]   "
                  f"[sd {v['macro_f1_sd_over_repeats']:.3f}; vote {v['macro_f1_majority_vote']:.3f}]")
        for k, v in res["paired_differences"].items():
            print(f"   {k:<16} {v['difference']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
                  f"{'' if v['excludes_zero'] else '   (CI includes 0)'}")
    print("\nderived parking_status")
    for f, v in der.items():
        print(f"   {f:<9} {v['macro_f1']:.3f} [{v['macro_f1_ci95'][0]:.3f}, {v['macro_f1_ci95'][1]:.3f}]")
    print(f"\nsaved {res_path}\n      {pred_path}\n({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="data/cvat/batch1")
    ap.add_argument("--margin", type=float, default=1.6)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--boot", type=int, default=2000)
    main(ap.parse_args())
