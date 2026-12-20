"""
Smart Park — Per-vehicle parking attribute classifier (linear probe).

Trains three independent binary classifiers on per-vehicle features. Three
feature sets are selectable with --features:

    cnn        512-d frozen ImageNet ResNet-18 features of the vehicle crop
    geom       16 hand-computed geometry features from the vehicle polygon
               and its neighbours (tilt, elongation, area, position, distance
               to nearest vehicles, local density, angle relative to the
               neighbouring vehicles)
    cnn+geom   both concatenated (default)

Targets:

    angle_status     proper | wrong_angle
    position_status  inside | outside
    clutter_status   no     | yes

parking_status is NOT trained. It is derived as the logical OR of the three,
a relationship that holds exactly on all 1114 annotated vehicles.

Evaluation is 5-fold cross-validation GROUPED BY IMAGE. Vehicles from one
photograph share background, lighting and camera pose, and are often adjacent
or overlapping, so splitting individual vehicles at random would leak
near-identical crops between train and test and inflate every score. Every
vehicle from an image therefore stays wholly within one fold.

IMPORTANT CAVEAT on the geometry features. In this evaluation they are
computed from the ANNOTATED polygons. At inference they would come from the
detector's own predicted masks, which are noisier -- particularly the tilt
term. The geometry-based scores here should therefore be read as an upper
bound, and must be re-measured end to end on detector output before being
reported as system performance.

Deliberately dependency-free beyond torch/torchvision/numpy: logistic
regression and all metrics are implemented here rather than pulling
scikit-learn into an environment that is currently running a working demo.

Usage:
    python scripts/train_attribute_probe.py
    python scripts/train_attribute_probe.py --margin 2.0 --folds 5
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
import torch
import torch.nn as nn

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

ATTRS = {
    "angle_status": ("proper", "wrong_angle"),      # (negative, positive)
    "position_status": ("inside", "outside"),
    "clutter_status": ("no", "yes"),
}


# ── Feature extraction ────────────────────────────────────────────────

def build_backbone():
    """Frozen ImageNet ResNet-18 truncated at the pooled feature vector."""
    from torchvision.models import resnet18, ResNet18_Weights
    w = ResNet18_Weights.IMAGENET1K_V1
    m = resnet18(weights=w)
    m.fc = nn.Identity()
    m.eval()
    for p in m.parameters():
        p.requires_grad = False
    return m, w.transforms()


def crop_with_context(img, row, margin: float, size: int):
    """Crop the vehicle with surrounding context.

    position_status and clutter_status are properties of a vehicle's
    SURROUNDINGS, not of the vehicle alone -- whether it sits inside its bay,
    and how crowded its neighbourhood is. A tight crop discards exactly that
    evidence, so the box is expanded about its centre by `margin` before
    cropping.
    """
    import cv2
    x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = (x2 - x1) * margin, (y2 - y1) * margin
    H, W = img.shape[:2]
    a = max(0, int(cx - w / 2)); b = max(0, int(cy - h / 2))
    c = min(W, int(cx + w / 2)); d = min(H, int(cy + h / 2))
    if c <= a or d <= b:
        return None
    return cv2.resize(img[b:d, a:c], (size, size), interpolation=cv2.INTER_AREA)


def extract_features(manifest_path: Path, img_dir: Path, margin: float,
                     size: int = 224, batch: int = 32):
    import cv2
    rows = list(csv.DictReader(io.open(manifest_path, encoding="utf-8-sig")))
    model, tf = build_backbone()

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    feats, kept = [], []
    buf, buf_idx = [], []
    by_img = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_img[r["image"]].append((i, r))

    t0 = time.time()
    done = 0
    for image_name, items in by_img.items():
        img = cv2.imread(str(img_dir / image_name))
        if img is None:
            continue
        for i, r in items:
            c = crop_with_context(img, r, margin, size)
            if c is None:
                continue
            buf.append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
            buf_idx.append(i)
            if len(buf) == batch:
                feats.append(_forward(model, buf, mean, std)); kept += buf_idx
                buf, buf_idx = [], []
        done += 1
        if done % 20 == 0:
            print(f"   {done}/{len(by_img)} images  ({time.time()-t0:.0f}s)", flush=True)
    if buf:
        feats.append(_forward(model, buf, mean, std)); kept += buf_idx

    X = np.concatenate(feats, 0)
    rows_kept = [rows[i] for i in kept]
    print(f"   features: {X.shape} in {time.time()-t0:.0f}s")
    return X, rows_kept


def geometric_features(manifest_path: Path, label_dir: Path):
    """Hand-computed geometry per vehicle, from the annotated polygons.

    Motivation: two of the three attributes are not really appearance
    questions. clutter_status is about how crowded a vehicle's neighbourhood
    is, and angle_status is about how the vehicle sits relative to vertical.
    Both are measurable directly from the shapes, and a frozen ImageNet
    feature vector of a cropped photograph is a poor instrument for either.

    At inference these same features come free from the detector's own
    predictions, so nothing here requires the ground-truth polygons.
    """
    import cv2
    rows = list(csv.DictReader(io.open(manifest_path, encoding="utf-8-sig")))
    by_img = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_img[r["image"]].append((i, r))

    F = np.zeros((len(rows), 16), np.float32)
    for image_name, items in by_img.items():
        lab = label_dir / (Path(image_name).stem + ".txt")
        polys = load_polygons_norm(lab)
        if len(polys) != len(items):
            continue
        cents = np.array([p.mean(0) for p in polys])
        areas = np.array([cv2.contourArea(p.astype(np.float32)) for p in polys])

        # Absolute orientation of each vehicle, as a signed angle in (-90, 90].
        raw = []
        for poly in polys:
            (_, _), (w, h), ang = cv2.minAreaRect(poly.astype(np.float32))
            if w < h:
                ang += 90
            raw.append(((ang + 90) % 180) - 90)
        raw = np.array(raw, np.float32)

        # "Wrong angle" is a judgement RELATIVE to how the neighbouring
        # vehicles are parked, not relative to absolute vertical: a whole row
        # parked at 30 degrees is orderly, one bike at 30 degrees in an
        # otherwise square row is not. These features encode that difference.
        med = float(np.median(raw))
        dev_img = np.abs(((raw - med + 90) % 180) - 90)          # vs image median

        for k, ((i, r), poly) in enumerate(zip(items, polys)):
            (cx, cy), (w, h), ang = cv2.minAreaRect(poly.astype(np.float32))
            if w < h:
                w, h = h, w
            tilt = abs(raw[k])
            elong = w / max(h, 1e-6)
            d = np.linalg.norm(cents - cents[k], axis=1)
            d[k] = 9e9
            nn = float(d.min()) if len(d) > 1 else 1.0
            kk = min(3, len(polys) - 1)   # other vehicles only (fixed 20 Dec 2026)
            near = np.sort(d)[:kk]

            # Same idea, but against the 3 physically nearest vehicles only.
            if len(polys) > 1:
                nb = np.argsort(d)[:kk]
                dev_loc = float(np.abs(((raw[k] - np.median(raw[nb]) + 90) % 180) - 90))
                spread = float(np.std(raw[nb]))
            else:
                dev_loc, spread = 0.0, 0.0

            F[i] = [
                tilt / 90.0,
                min(elong, 10) / 10.0,
                float(areas[k]),
                float(cents[k][0]), float(cents[k][1]),
                nn,
                float(near.mean()) if len(d) > 1 else 1.0,
                float((d < 0.10).sum()), float((d < 0.15).sum()), float((d < 0.20).sum()),
                float(len(polys)),                        # vehicles in this image
                float(areas[k] / max(areas.mean(), 1e-9)),  # size vs peers
                float(dev_img[k]) / 90.0,                 # angle vs image median
                dev_loc / 90.0,                           # angle vs 3 nearest
                spread / 90.0,                            # how varied neighbours are
                float(np.std(raw)) / 90.0,                # how varied the image is
            ]
    return F


def load_polygons_norm(label_path: Path):
    out = []
    for line in io.open(label_path, encoding="utf-8").read().splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        v = [float(x) for x in parts[1:]]
        out.append(np.array([[v[i], v[i + 1]] for i in range(0, len(v) - 1, 2)], np.float32))
    return out


def _forward(model, imgs, mean, std):
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float() / 255.0
    x = (x - mean) / std
    with torch.no_grad():
        return model(x).numpy()


# ── Logistic regression (torch, no sklearn) ───────────────────────────

def fit_logreg(Xtr, ytr, epochs=300, lr=0.05, wd=1e-3, pos_weight=None, seed=0):
    """Binary logistic regression, full-batch, L2 regularised.

    Initialisation is seeded so that a re-run reproduces every score exactly.
    """
    torch.manual_seed(seed)
    Xt = torch.from_numpy(Xtr).float()
    yt = torch.from_numpy(ytr).float()
    lin = nn.Linear(Xt.shape[1], 1)
    opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=wd)
    pw = torch.tensor([pos_weight]) if pos_weight else None
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossf(lin(Xt).squeeze(1), yt)
        loss.backward()
        opt.step()
    return lin


def predict(lin, X):
    with torch.no_grad():
        p = torch.sigmoid(lin(torch.from_numpy(X).float()).squeeze(1)).numpy()
    return (p >= 0.5).astype(int), p


# ── Metrics (no sklearn) ──────────────────────────────────────────────

def binary_metrics(y_true, y_pred):
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    def prf(tp_, fp_, fn_):
        p = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
        r = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return p, r, f

    p1, r1, f1 = prf(tp, fp, fn)          # positive class
    p0, r0, f0 = prf(tn, fn, fp)          # negative class
    acc = (tp + tn) / max(1, len(y_true))
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "acc": acc,
        "prec_pos": p1, "rec_pos": r1, "f1_pos": f1,
        "prec_neg": p0, "rec_neg": r0, "f1_neg": f0,
        "macro_f1": (f1 + f0) / 2,
        "balanced_acc": (r1 + r0) / 2,
    }



def majority_baseline(y):
    """Metrics for the trivial classifier that always predicts the majority class.

    Reported alongside every result. With a 75/25 split, 'always violation'
    scores 75% accuracy while being useless, so accuracy alone cannot show
    whether a model learned anything. Its macro-F1 is the number to beat.
    """
    maj = 1 if y.mean() >= 0.5 else 0
    yp = np.full_like(y, maj)
    m = binary_metrics(y, yp)
    return m["macro_f1"], m["balanced_acc"], m["acc"]


def grouped_folds(groups, k, seed=42):
    """K folds that never split one image across folds."""
    uniq = sorted(set(groups))
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    assign = {g: i % k for i, g in enumerate(uniq)}
    return np.array([assign[g] for g in groups])


# ── Main ──────────────────────────────────────────────────────────────

def main(a):
    batch_dir = BASE / a.batch
    manifest = batch_dir / "manifest.csv"
    print(f"manifest: {manifest}")
    print(f"context margin: {a.margin}x   folds: {a.folds}   seed: {a.seed}\n")

    print("extracting frozen ResNet-18 features ...")
    Xc, rows = extract_features(manifest, batch_dir / "images", a.margin)
    Xg_all = geometric_features(manifest, batch_dir / "labels")
    all_rows = list(csv.DictReader(io.open(manifest, encoding="utf-8-sig")))
    idx = {(r["image"], r["object_id"]): i for i, r in enumerate(all_rows)}
    Xg = np.stack([Xg_all[idx[(r["image"], r["object_id"])]] for r in rows])

    def std(M):
        return (M - M.mean(0)) / (M.std(0) + 1e-6)

    variants = {"cnn": std(Xc), "geom": std(Xg),
                "cnn+geom": np.concatenate([std(Xc), std(Xg)], 1)}
    X = variants[a.features]
    print(f"feature set '{a.features}': {X.shape}")

    groups = np.array([r["image"] for r in rows])
    folds = grouped_folds(groups, a.folds, a.seed)
    print(f"\n{len(rows)} vehicles, {len(set(groups))} images, "
          f"fold sizes {[int((folds==i).sum()) for i in range(a.folds)]}\n")

    results = collections.defaultdict(list)
    preds_all = {attr: np.zeros(len(rows), int) for attr in ATTRS}
    truth_all = {attr: np.zeros(len(rows), int) for attr in ATTRS}

    for attr, (neg, pos) in ATTRS.items():
        y = np.array([1 if r[attr] == pos else 0 for r in rows])
        truth_all[attr] = y
        for f in range(a.folds):
            tr, te = folds != f, folds == f
            n_pos, n_neg = int(y[tr].sum()), int((~y[tr].astype(bool)).sum())
            lin = fit_logreg(X[tr], y[tr], pos_weight=n_neg / max(1, n_pos))
            yp, _ = predict(lin, X[te])
            preds_all[attr][te] = yp
            results[attr].append(binary_metrics(y[te], yp))

    # ── report ────────────────────────────────────────────────────────
    print("=" * 72)
    print("PER-ATTRIBUTE RESULTS  (5-fold grouped CV, mean +/- std across folds)")
    print("=" * 72)
    summary = {}
    for attr, (neg, pos) in ATTRS.items():
        ms = results[attr]
        y = truth_all[attr]
        base = max(y.mean(), 1 - y.mean())          # majority-class accuracy
        def agg(k): return np.mean([m[k] for m in ms]), np.std([m[k] for m in ms])
        mf, mfs = agg("macro_f1"); ba, bas = agg("balanced_acc"); ac, acs = agg("acc")
        print(f"\n{attr}   (positive class = '{pos}', {int(y.sum())}/{len(y)} = {y.mean()*100:.1f}%)")
        print(f"   macro-F1        {mf:.3f} +/- {mfs:.3f}")
        print(f"   balanced acc    {ba:.3f} +/- {bas:.3f}")
        bmf, bba, bac = majority_baseline(y)
        print(f"   accuracy        {ac:.3f} +/- {acs:.3f}")
        print(f"   TRIVIAL BASELINE (always majority): macro-F1 {bmf:.3f}  "
              f"balanced acc {bba:.3f}  accuracy {bac:.3f}")
        print(f"   -> macro-F1 gain over trivial: {mf-bmf:+.3f}")
        print(f"   '{pos}'  precision {np.mean([m['prec_pos'] for m in ms]):.3f} "
              f"recall {np.mean([m['rec_pos'] for m in ms]):.3f} "
              f"F1 {np.mean([m['f1_pos'] for m in ms]):.3f}")
        print(f"   '{neg}'  precision {np.mean([m['prec_neg'] for m in ms]):.3f} "
              f"recall {np.mean([m['rec_neg'] for m in ms]):.3f} "
              f"F1 {np.mean([m['f1_neg'] for m in ms]):.3f}")
        cm = binary_metrics(y, preds_all[attr])
        print(f"   pooled confusion  TN {cm['tn']:>4}  FP {cm['fp']:>4}")
        print(f"                     FN {cm['fn']:>4}  TP {cm['tp']:>4}")
        summary[attr] = {"macro_f1": mf, "macro_f1_std": mfs, "balanced_acc": ba,
                         "accuracy": ac, "majority_baseline": float(base),
                         "confusion": {k: cm[k] for k in ("tn", "fp", "fn", "tp")}}

    # derived parking_status, from PREDICTED attributes
    print("\n" + "=" * 72)
    print("DERIVED parking_status  (OR of the three PREDICTED attributes)")
    print("=" * 72)
    yv = np.array([1 if r["parking_status"] == "violation" else 0 for r in rows])
    pv = ((preds_all["angle_status"] == 1) |
          (preds_all["position_status"] == 1) |
          (preds_all["clutter_status"] == 1)).astype(int)
    m = binary_metrics(yv, pv)
    base = max(yv.mean(), 1 - yv.mean())
    print(f"   violations in data  {int(yv.sum())}/{len(yv)} = {yv.mean()*100:.1f}%")
    print(f"   macro-F1        {m['macro_f1']:.3f}")
    print(f"   balanced acc    {m['balanced_acc']:.3f}")
    bmf, bba, bac = majority_baseline(yv)
    print(f"   accuracy        {m['acc']:.3f}")
    print(f"   TRIVIAL BASELINE (always 'violation'): macro-F1 {bmf:.3f}  "
          f"balanced acc {bba:.3f}  accuracy {bac:.3f}")
    print(f"   -> macro-F1 gain over trivial: {m['macro_f1']-bmf:+.3f}")
    print(f"   'violation' precision {m['prec_pos']:.3f} recall {m['rec_pos']:.3f} F1 {m['f1_pos']:.3f}")
    print(f"   'proper'    precision {m['prec_neg']:.3f} recall {m['rec_neg']:.3f} F1 {m['f1_neg']:.3f}")
    print(f"   confusion  TN {m['tn']:>4}  FP {m['fp']:>4}")
    print(f"              FN {m['fn']:>4}  TP {m['tp']:>4}")
    summary["parking_status_derived"] = {
        "macro_f1": m["macro_f1"], "balanced_acc": m["balanced_acc"],
        "accuracy": m["acc"], "majority_baseline": float(base),
        "confusion": {k: m[k] for k in ("tn", "fp", "fn", "tp")}}

    out = BASE / "data" / "cvat" / f"probe_{a.features}_m{a.margin}.json"
    out.write_text(json.dumps({"config": vars(a), "results": summary}, indent=2))
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="data/cvat/batch1")
    ap.add_argument("--margin", type=float, default=1.6)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--features", default="cnn+geom",
                    choices=["cnn", "geom", "cnn+geom"])
    main(ap.parse_args())
