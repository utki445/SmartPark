"""
Smart Park — Dataset integrity checks reported in the paper's dataset section.

  1. Size and label distribution of the annotated set.
  2. The derived-status relationship: parking_status is violation exactly when
     angle is wrong, position is outside, or clutter is present.
  3. Per-vehicle (not per-image) annotation: how many images have angle_status
     varying across their instances, and how many have all three attributes
     constant.
  4. Label-to-instance join validation. attributes.csv and the polygon export
     are joined positionally within each image. If the join were mis-ordered,
     clutter_status would not track the polygon's own neighbourhood. Statistic:
     AUC = P(nn_dist of a clutter=yes vehicle > nn_dist of a clutter=no vehicle),
     where nn_dist is the distance to the nearest other polygon centroid; a
     correct join gives a value near 0. The null distribution permutes the
     row-to-polygon assignment WITHIN each image, which preserves every
     image-level effect and destroys only the per-instance correspondence.
  5. Viewpoint diversity. Each image is reduced to a 32x32 grey-level
     signature; two images share a viewpoint if their signatures correlate
     above 0.95. Distinct viewpoints = connected components of that graph.

Usage:
    python scripts/dataset_checks.py
"""

import argparse
import collections
import csv
import io
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent


def polygons(label_path):
    out = []
    for line in label_path.read_text().splitlines():
        v = line.split()
        if len(v) >= 7:
            out.append(np.array(v[1:], np.float32).reshape(-1, 2))
    return out


def auc_greater(pos, neg):
    """P(pos > neg) with ties counted as one half."""
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg).sum() + 0.5 * (pos == neg).sum()) / (pos.size * neg.size))


def main(a):
    import cv2

    bdir = BASE / a.batch
    rows = list(csv.DictReader(io.open(bdir / "manifest.csv", encoding="utf-8-sig")))
    by_img = collections.defaultdict(list)
    for r in rows:
        by_img[r["image"]].append(r)
    n = len(rows)
    out = {"images": len(by_img), "instances": n}

    # 1. distribution
    per = [len(v) for v in by_img.values()]
    out["instances_per_image"] = dict(mean=n / len(by_img), min=min(per), max=max(per))
    dist = {}
    for attr, pos in (("parking_status", "violation"), ("angle_status", "wrong_angle"),
                      ("position_status", "outside"), ("clutter_status", "yes")):
        k = sum(r[attr] == pos for r in rows)
        dist[attr] = dict(positive=pos, count=k, share=k / n)
    out["label_distribution"] = dist

    # 2. derived status
    holds = sum((r["parking_status"] == "violation") ==
                (r["angle_status"] == "wrong_angle" or r["position_status"] == "outside"
                 or r["clutter_status"] == "yes") for r in rows)
    out["derived_status_holds"] = dict(holds=holds, total=n)

    # 3. per-vehicle annotation
    vary = sum(len({r["angle_status"] for r in v}) > 1 for v in by_img.values())
    allconst = sum(all(len({r[k] for r in v}) == 1
                       for k in ("angle_status", "position_status", "clutter_status"))
                   for v in by_img.values())
    out["per_vehicle"] = dict(images_angle_varies=vary, images_all_constant=allconst)

    # 4. join validation by within-image permutation
    nn, lab, grp = [], [], []
    for img, recs in sorted(by_img.items()):
        polys = polygons(bdir / "labels" / (Path(img).stem + ".txt"))
        if len(polys) != len(recs) or len(polys) < 2:
            continue
        c = np.array([p.mean(0) for p in polys])
        d = np.linalg.norm(c[:, None] - c[None], axis=2)
        np.fill_diagonal(d, np.inf)
        nn.append(d.min(1))
        lab.append(np.array([r["clutter_status"] == "yes" for r in recs]))
    nn_all = np.concatenate(nn)

    def stat(labels):
        y = np.concatenate(labels)
        return auc_greater(nn_all[y], nn_all[~y])

    obs = stat(lab)
    rng = np.random.RandomState(a.seed)
    null = np.array([stat([rng.permutation(l) for l in lab]) for _ in range(a.perms)])
    p = (1 + int((null <= obs).sum())) / (a.perms + 1)
    out["join_validation"] = dict(auc=obs, null_mean=float(null.mean()),
                                  null_min=float(null.min()), permutations=a.perms, p=p)

    # 5. viewpoint diversity
    names = sorted(by_img)
    sig = []
    for nm in names:
        g = cv2.imread(str(bdir / "images" / nm), cv2.IMREAD_GRAYSCALE)
        s = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        sig.append((s - s.mean()) / (s.std() + 1e-6))
    S = np.array(sig)
    C = S @ S.T / S.shape[1]
    iu = np.triu_indices(len(names), 1)
    parent = list(range(len(names)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i, j in zip(*iu):
        if C[i, j] > 0.95:
            parent[find(i)] = find(j)
    out["viewpoints"] = dict(pairs=len(iu[0]), pairs_corr_gt_0_95=int((C[iu] > 0.95).sum()),
                             mean_pairwise_corr=float(C[iu].mean()),
                             distinct=len({find(i) for i in range(len(names))}))

    print(json.dumps(out, indent=2))
    path = BASE / "data" / "cvat" / "dataset_checks.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"saved: {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="data/cvat/batch1")
    ap.add_argument("--perms", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
