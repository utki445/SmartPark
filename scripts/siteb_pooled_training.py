"""
Smart Park - EXPLORATORY: does adding Site B to training help? (question raised 27 Dec 2026)

Site B photographs are split into 5 image-grouped folds, 10 repeats. Each fold is tested by a
classifier fitted on all matched Site A detections PLUS the other four Site B folds. Compare with
the frozen Site A model and Site-B-only training in data/cvat/siteB_results.json. Also scores the
pooled models on held-out Site A folds, to see what pooling costs there.
Not a replacement for the independent Site B test.
"""
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from scripts.eval_site_b import ATTRS, boot, build, fit, load_a, load_b, rows, metrics  # noqa: E402
from scripts.eval_end_to_end import grouped_folds, trivial  # noqa: E402
from scripts.siteb_detect import cache_path  # noqa: E402

W, out = "yolov8s-seg.pt", {}
(Xa, Ga, Ra), (Xb, Gb, Rb) = (rows(build(g, json.loads(cache_path(s, W).read_text()))) for g, s in ((load_a(), "A"), (load_b(), "B")))
for at in ATTRS:
    ya = np.array([r[at] for r in Ra]); yb = np.array([r[at] for r in Rb]); k = yb >= 0
    xb, yb, gb = Xb[k], yb[k], Gb[k]; PA, PB = [], []
    for r in range(10):
        fa, fb = grouped_folds(Ga, 5, 42 + r), grouped_folds(gb, 5, 42 + r); pa, pb = np.zeros_like(ya), np.zeros_like(yb)
        for f in range(5):
            h = fit(np.concatenate([Xa, xb[fb != f]]), np.concatenate([ya, yb[fb != f]])); pb[fb == f] = h(xb[fb == f]) >= 0
            h = fit(np.concatenate([Xa[fa != f], xb]), np.concatenate([ya[fa != f], yb])); pa[fa == f] = h(Xa[fa == f]) >= 0
        PA.append(pa); PB.append(pb)
    out[at] = {}
    for s, y, P, G in (("test_B", yb, PB, gb), ("test_A", ya, PA, Ga)):
        m = [metrics(y, p) for p in P]
        out[at][s] = dict(n=len(y), positives=int(y.sum()), macro_f1=round(float(np.mean([q["macro_f1"] for q in m])), 4), ci95=boot(G, y, np.array(P))[:2],
                          trivial=round(trivial(y)["macro_f1"], 4), recall=round(float(np.mean([q["r1"] for q in m])), 4), false_alarm_rate=round(float(np.mean([1 - q["r0"] for q in m])), 4))
        print(at, s, out[at][s], flush=True)
(BASE / "data/cvat/siteB_pooled_training.json").write_text(json.dumps(out, indent=2))
