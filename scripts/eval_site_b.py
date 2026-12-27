"""
Smart Park - Site B (railway parking) evaluation with the Site A protocol.

PRIMARY    Frozen transfer. The three attribute classifiers are fitted on all matched
           Site A detections (same features, seed and settings as Table 13) and applied
           to Site B unchanged. No Site B label is used for fitting, scaling or thresholds.
SECONDARY  Site-B-only image-grouped cross-validation (5 folds x 10 repeats), i.e. the
           Site A protocol repeated on Site B. Unstable: 5-10 positives per attribute.

Labels marked 'unknown' by the annotator are excluded attribute by attribute; they are
never counted as compliant. A vehicle split into several polygon parts is one vehicle
(its box is the union of the parts).

Usage: python scripts/eval_site_b.py [--weights yolov8s-seg.pt yolo11s-seg.pt ...]
Needs: scripts/siteb_detect.py output for both sites.
Out:   data/cvat/siteB_results.json, data/cvat/siteB_results_table.csv
"""
import argparse
import collections
import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.stats import beta, rankdata

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from compliance.instance_features import instance_geometry, mask_orientation  # noqa: E402
from scripts.eval_end_to_end import ATTRS, fit_logreg, match, metrics, predict, trivial  # noqa: E402
from scripts.eval_feature_groups import CONFIGS, GROUPS  # noqa: E402
from scripts.eval_system_level import detection_report, oof_predictions  # noqa: E402
from scripts.siteb_detect import cache_path  # noqa: E402

CONF, IOU, BOOT = 0.25, 0.5, 2000
RAW = BASE / "data/siteB_raw"


def load_a():
    gt = collections.defaultdict(list)
    for r in csv.DictReader(open(BASE / "data/cvat/batch1/manifest.csv", encoding="utf-8-sig")):
        gt[r["image"]].append(dict(box=[float(r[k]) for k in ("x1", "y1", "x2", "y2")],
                                   viol=int(r["parking_status"] == "violation"),
                                   **{a: int(r[a] == p) for a, (n, p) in ATTRS.items()}))
    return gt


def load_b():
    rec = {r["instance_id"]: r for r in csv.DictReader(open(RAW / "vehicle_attributes.csv", encoding="utf-8-sig"))}
    gt = {}
    for im in ET.parse(RAW / "annotations.xml").getroot().findall("image"):
        parts = collections.defaultdict(list)
        for p in im.findall("polygon"):
            iid = next(x.text for x in p.findall("attribute") if x.get("name") == "instance_id")
            parts[iid] += [tuple(map(float, q.split(","))) for q in p.get("points").split(";")]
        L = []
        for iid, pts in sorted(parts.items()):
            q = np.asarray(pts); r = rec[iid]
            y = {a: (1 if r[a] == p else 0 if r[a] == n else -1) for a, (n, p) in ATTRS.items()}
            L.append(dict(id=iid, box=[*q.min(0), *q.max(0)], ang=mask_orientation(q),
                          viol={"violation": 1, "proper": 0}.get(r["parking_status_derived"], -1),
                          unc=int(r["uncertain"] == "yes"), **y))
        gt[im.get("name")] = L
    return gt


def build(gt, det):
    """Per-image detector features at the serving threshold, plus matches."""
    per = {}
    for n in sorted(gt):
        v = det[n]; k = [i for i, s in enumerate(v["scores"]) if s >= CONF]
        kp = [v["preds"][i] for i in k]
        per[n] = dict(preds=v["preds"], scores=v["scores"], gts=[g["box"] for g in gt[n]], recs=gt[n],
                      W=v["W"], H=v["H"], kp=kp, m=match(kp, [g["box"] for g in gt[n]], IOU),
                      F=instance_geometry(kp, v["W"], v["H"], angles=[v["angs"][i] for i in k], include_box_angle=True))
    return per


def rows(per):
    X, G, R = [], [], []
    for n, v in per.items():
        for pi, gi, _ in v["m"]:
            X.append(v["F"][pi]); G.append(n); R.append(v["recs"][gi])
    return np.asarray(X, np.float32), np.asarray(G), R


def fit(X, y):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    lin = fit_logreg((X - mu) / sd, y, pos_weight=float((y == 0).sum()) / max(1, int((y == 1).sum())))
    w, b = lin.weight.detach().numpy()[0], float(lin.bias.detach())
    return lambda Z: ((Z - mu) / sd) @ w + b


def auc(y, s):
    n1 = int(y.sum()); n0 = len(y) - n1
    return None if not n1 or not n0 else round(float((rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), 4)


def cp(k, n):
    if not n: return None
    return [round(float(beta.ppf(.025, k, n - k + 1)) if k else 0.0, 4), round(float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.0, 4)]


def boot(G, y, P, seed=42):
    """Image-clustered 95% interval of macro-F1 (mean over the prediction rows in P).

    Resampling images only re-weights per-image confusion counts, so the draws are
    evaluated from those counts instead of re-indexing every vehicle.
    """
    P = np.atleast_2d(P); u, inv = np.unique(G, return_inverse=True)
    rng = np.random.RandomState(seed)
    W = np.stack([np.bincount(rng.randint(0, len(u), len(u)), minlength=len(u)) for _ in range(BOOT)]).astype(float)
    cnt = lambda c: np.stack([np.bincount(inv, weights=r.astype(float), minlength=len(u)) for r in c]).T  # images x rows
    tp, fp, fn, tn = (W @ cnt(c) for c in ((P == 1) & (y == 1), (P == 1) & (y == 0), (P == 0) & (y == 1), (P == 0) & (y == 0)))
    f1 = lambda t, e, g: np.where(t > 0, 2 * t / np.maximum(2 * t + e + g, 1), 0.0)
    v = ((f1(tp, fp, fn) + f1(tn, fn, fp)) / 2).mean(1)
    v = v[((tp + fn)[:, 0] > 0) & ((tn + fp)[:, 0] > 0)]
    return [round(float(np.percentile(v, q)), 4) for q in (2.5, 97.5)] + [len(v)]


def score(y, p, s, G, total_pos):
    m = metrics(y, p)
    ci = boot(G, y, p)
    return dict(n=len(y), positives=int(y.sum()), tp=m["tp"], fp=m["fp"], fn=m["fn"], tn=m["tn"],
                macro_f1=round(m["macro_f1"], 4), macro_f1_ci95=ci[:2], valid_draws=ci[2],
                trivial_macro_f1=round(trivial(y)["macro_f1"], 4), accuracy=round(m["acc"], 4),
                trivial_accuracy=round(trivial(y)["acc"], 4), recall=round(m["r1"], 4), recall_exact_ci95=cp(m["tp"], m["tp"] + m["fn"]),
                false_alarm_rate=round(1 - m["r0"], 4), balanced_accuracy=round(m["bal"], 4), auc=auc(y, s) if s is not None else None,
                effective_recall_all_positives=round(m["tp"] / total_pos, 4) if total_pos else None, positives_annotated=total_pos)


def cv(X, y, G):
    _, pr, P = oof_predictions(X, y, G, 5, 10, 42)
    ci = boot(G, y, P)
    return dict(n=len(y), positives=int(y.sum()), macro_f1=round(float(np.mean(pr)), 4), macro_f1_ci95=ci[:2],
                repeat_sd=round(float(np.std(pr)), 4), trivial_macro_f1=round(trivial(y)["macro_f1"], 4),
                recall=round(float(np.mean([metrics(y, p)["r1"] for p in P])), 4),
                false_alarm_rate=round(float(np.mean([1 - metrics(y, p)["r0"] for p in P])), 4))


def det_summary(per):
    r = detection_report(per, [0.10, 0.15, 0.20, 0.25, 0.35, 0.50])
    s = next(x for x in r["confidence_sweep"] if x["conf"] == CONF)
    return dict(**s, **r["ap"], annotated=r["ground_truth_instances"], sweep=r["confidence_sweep"])


def main(a):
    A, B = load_a(), load_b()
    allB = [g for v in B.values() for g in v]
    out = dict(protocol=dict(conf=CONF, match_iou=IOU, imgsz=640, bootstrap=BOOT, seed=42),
               siteB=dict(images=len(B), vehicles=len(allB), **{at: {k: sum(g[at] == v for g in allB) for k, v in
                          (("negative", 0), ("positive", 1), ("unknown", -1))} for at in ATTRS},
                          violations=sum(g["viol"] == 1 for g in allB),
                          violations_flagged_uncertain=sum(g["viol"] == 1 and g["unc"] for g in allB)), detectors={})
    tab = []
    for w in a.weights:
        if not all(cache_path(s, w).exists() for s in "AB"):
            print("skip (no cache)", w); continue
        pa, pb = (build(g, json.loads(cache_path(s, w).read_text())) for g, s in ((A, "A"), (B, "B")))
        Xa, Ga, Ra = rows(pa); Xb, Gb, Rb = rows(pb)
        d = dict(detection=dict(A=det_summary(pa), B=det_summary(pb)), siteA_cv={}, transfer={}, siteB_cv={}, polygon_input_transfer={})
        # polygon geometry as input: removes missed/false detections
        Fg = np.concatenate([instance_geometry([g["box"] for g in v["recs"]], v["W"], v["H"], angles=[g["ang"] for g in v["recs"]],
                                               include_box_angle=True) for v in pb.values()])
        Gg = np.asarray([n for n, v in pb.items() for _ in v["recs"]]); Rg = [g for v in pb.values() for g in v["recs"]]
        S, heads = {}, {}
        for at in ATTRS:
            ya = np.array([r[at] for r in Ra]); yb = np.array([r[at] for r in Rb]); k = yb >= 0
            d["siteA_cv"][at] = cv(Xa, ya, Ga)
            h = heads[at] = fit(Xa, ya); S[at] = h(Xb)
            d["transfer"][at] = score(yb[k], (S[at][k] >= 0).astype(int), S[at][k], Gb[k], sum(g[at] == 1 for g in allB))
            d["siteB_cv"][at] = cv(Xb[k], yb[k], Gb[k])
            yg = np.array([g[at] for g in Rg]); kg = yg >= 0; sg = h(Fg)
            d["polygon_input_transfer"][at] = score(yg[kg], (sg[kg] >= 0).astype(int), sg[kg], Gg[kg], int((yg == 1).sum()))
        yv = np.array([r["viol"] for r in Rb]); k = yv >= 0; pv = np.any([S[x] >= 0 for x in ATTRS], 0).astype(int)
        d["transfer"]["parking_status"] = score(yv[k], pv[k], None, Gb[k], sum(g["viol"] == 1 for g in allB))
        # position: how predictions depend on the left/right photo edge, by annotator label
        e = collections.defaultdict(lambda: [0, 0]); Wd = {n: v["W"] for n, v in pb.items()}
        for i, r in enumerate(Rb):
            near = min(r["box"][0], Wd[Gb[i]] - r["box"][2]) <= 0.015 * Wd[Gb[i]]
            c = e[("edge" if near else "interior") + "|" + {0: "inside", 1: "outside", -1: "unknown"}[r["position_status"]]]
            c[0] += 1; c[1] += int(S["position_status"][i] >= 0)
        d["position_by_edge_n_predictedoutside"] = dict(e)
        if w == "yolov8s-seg.pt":
            f = {}
            for c, gs in CONFIGS.items():
                col = sorted(x for g in gs for x in GROUPS[g]); f[c] = dict(groups="+".join(gs))
                for at in ATTRS:
                    ya = np.array([r[at] for r in Ra]); yb = np.array([r[at] for r in Rb]); k = yb >= 0
                    s = fit(Xa[:, col], ya)(Xb[:, col])[k]; m = metrics(yb[k], (s >= 0).astype(int))
                    f[c][at] = dict(transfer_macro_f1=round(m["macro_f1"], 4), auc=auc(yb[k], s), recall=round(m["r1"], 4),
                                    false_alarm_rate=round(1 - m["r0"], 4), siteB_cv_macro_f1=round(float(np.mean(oof_predictions(Xb[k][:, col], yb[k], Gb[k], 5, 10, 42)[1])), 4))
            d["feature_groups"] = f
            # EXPLORATORY, run after seeing the primary result: is the failure an input-scale shift?
            x = {}; noarea = [i for i in range(15) if i != 2]
            Zb = (Xb - Xb.mean(0)) / (Xb.std(0) + 1e-6); Za = (Xa - Xa.mean(0)) / (Xa.std(0) + 1e-6)
            for nm, (P_, Q_) in dict(without_area_feature=(Xa[:, noarea], Xb[:, noarea]), siteB_label_free_standardisation=(Za, Zb)).items():
                x[nm] = {}
                for at in ATTRS:
                    ya = np.array([r[at] for r in Ra]); yb = np.array([r[at] for r in Rb]); k = yb >= 0
                    s_ = fit(P_, ya)(Q_)[k]
                    x[nm][at] = score(yb[k], (s_ >= 0).astype(int), s_, Gb[k], sum(g[at] == 1 for g in allB))
                    print("  explore", nm, at, {q: x[nm][at][q] for q in ("macro_f1", "macro_f1_ci95", "tp", "fp", "fn", "tn", "auc")})
            d["exploratory_shift_diagnostics"] = x
            mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
            d["feature_shift_sd_units"] = {str(i + 1): round(float((Xb[:, i].mean() - mu[i]) / sd[i]), 2) for i in range(15)}
        out["detectors"][w] = d
        print("\n==", w)
        for s in "AB":
            x = d["detection"][s]; print(f" det {s}: P {x['precision']} R {x['recall']} F1 {x['f1']} AP50 {x['AP50']} AP {x['AP@[.50:.95]']} tp/fp/fn {x['tp']}/{x['fp']}/{x['fn']}")
            tab.append([w, s, "detection", x["annotated"], "", x["f1"], "", x["recall"], x["precision"], x["AP50"], x["AP@[.50:.95]"]])
        for sec in ("siteA_cv", "transfer", "polygon_input_transfer", "siteB_cv"):
            for at, x in d[sec].items():
                print(f" {sec:<23}{at:<16} n {x['n']:<5} pos {x['positives']:<4} mF1 {x['macro_f1']} {x['macro_f1_ci95']} triv {x['trivial_macro_f1']} rec {x['recall']} FAR {x['false_alarm_rate']} auc {x.get('auc')} " + (f"tp/fp/fn/tn {x['tp']}/{x['fp']}/{x['fn']}/{x['tn']}" if "tp" in x else ""))
                tab.append([w, "A" if sec == "siteA_cv" else "B", sec + ":" + at, x["n"], x["positives"], x["macro_f1"], x["macro_f1_ci95"], x["recall"], x["false_alarm_rate"], x["trivial_macro_f1"], x.get("auc")])
        print(" edge", dict(e)); print(" fg", json.dumps(d.get("feature_groups"))); print(" shift", d.get("feature_shift_sd_units"))
    if a.part:
        (BASE / "build" / f"siteB_part_{a.part}.json").write_text(json.dumps(dict(out=out, tab=tab))); return
    if a.merge:
        for q in sorted((BASE / "build").glob("siteB_part_*.json")):
            z = json.loads(q.read_text()); out["detectors"].update(z["out"]["detectors"]); tab += z["tab"]
    (BASE / "data/cvat/siteB_results.json").write_text(json.dumps(out, indent=2))
    with open(BASE / "data/cvat/siteB_results_table.csv", "w", newline="", encoding="utf-8") as fh:
        c = csv.writer(fh); c.writerow(["detector", "site", "result", "n", "positives", "f1_or_macro_f1", "ci95", "recall", "precision_or_false_alarm_rate", "ap50_or_trivial_macro_f1", "ap_or_auc"]); c.writerows(tab)
    print(json.dumps(out["siteB"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", default=["yolov8n-seg.pt", "yolov8s-seg.pt", "yolov8m-seg.pt", "yolo11n-seg.pt", "yolo11s-seg.pt"])
    ap.add_argument("--part", help="write build/siteB_part_<name>.json only, so detectors can run in parallel")
    ap.add_argument("--merge", action="store_true", help="combine the parts (use with --weights none)")
    main(ap.parse_args())
