"""
Smart Park - YOLO11s-seg minus YOLOv8s-seg on both sites, paired image bootstrap (2,000 draws, seed 42).

Same size tier, image size 640, confidence 0.25, IoU 0.5. Reference polygons are not neutral: Site A's came
from YOLOv8n-seg, Site B's are reported to come from YOLO11x-seg, so each site may favour one family.
Attribute rows are Site A cross-validated macro-F1, each detector scored on its own matched vehicles.
Out: data/cvat/siteB_detector_compare.json
"""
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from scripts.eval_site_b import ATTRS, build, load_a, load_b, metrics, rows  # noqa: E402
from scripts.eval_system_level import oof_predictions  # noqa: E402
from scripts.siteb_detect import cache_path  # noqa: E402

out = {}
for s, gt in (("A", load_a()), ("B", load_b())):
    P = {w: build(gt, json.loads(cache_path(s, w).read_text())) for w in ("yolov8s-seg.pt", "yolo11s-seg.pt")}
    names = sorted(gt); rng = np.random.RandomState(42)
    D = [rng.randint(0, len(names), len(names)) for _ in range(2000)]
    C = {w: np.array([[len(p[n]["m"]), len(p[n]["kp"]), len(p[n]["gts"])] for n in names]) for w, p in P.items()}
    q = {"f1": lambda c: 2 * c[0] / (c[1] + c[2]), "precision": lambda c: c[0] / c[1], "recall": lambda c: c[0] / c[2]}
    for k, f in q.items():
        d = [f(C["yolo11s-seg.pt"][i].sum(0)) - f(C["yolov8s-seg.pt"][i].sum(0)) for i in D]
        out[f"{s}:{k}"] = dict(v8s=round(f(C["yolov8s-seg.pt"].sum(0)), 4), v11s=round(f(C["yolo11s-seg.pt"].sum(0)), 4),
                               diff_ci95=[round(float(np.percentile(d, x)), 4) for x in (2.5, 97.5)])
    if s == "A":
        for at in ATTRS:
            M, v = {}, {}
            for w, p in P.items():
                X, G, R = rows(p); y = np.array([r[at] for r in R]); O = oof_predictions(X, y, G, 5, 10, 42)[2]
                ix = np.array([names.index(g) for g in G])
                cnt = lambda c: np.stack([np.bincount(ix, weights=r.astype(float), minlength=len(names)) for r in c]).T
                T = [cnt(c) for c in ((O == 1) & (y == 1), (O == 1) & (y == 0), (O == 0) & (y == 1), (O == 0) & (y == 0))]

                def mf(i, T=T):
                    a, b, c, d = (t[i].sum(0) for t in T)
                    return float(np.mean((2 * a / (2 * a + b + c) + 2 * d / (2 * d + b + c)) / 2))
                M[w] = [mf(i) for i in D]; v[w] = mf(np.arange(len(names)))
            d = np.array(M["yolo11s-seg.pt"]) - np.array(M["yolov8s-seg.pt"])
            out[f"A:{at}"] = dict(v8s=round(v["yolov8s-seg.pt"], 4), v11s=round(v["yolo11s-seg.pt"], 4),
                                  diff_ci95=[round(float(np.percentile(d, x)), 4) for x in (2.5, 97.5)])
for k, r in out.items():
    print(k, r)
(BASE / "data/cvat/siteB_detector_compare.json").write_text(json.dumps(out, indent=2))
