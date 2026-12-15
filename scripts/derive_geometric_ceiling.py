"""
Smart Park — Performance ceiling of a perfect zone-based geometric engine.

The geometric engine can express wrong angle (alignment rule) and outside
position (containment rule), but has no rule for clutter. Assume it measures
both perfectly: it then predicts

    violation  <=>  angle == wrong_angle  OR  position == outside

and every error it makes is a vehicle whose only fault is clutter. This is
arithmetic on the ground-truth labels, NOT a measured result; it bounds what
any zone configuration could achieve on this dataset.

Usage:
    python scripts/derive_geometric_ceiling.py
"""

import argparse
import csv
import io
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent


def scores(yt, yp):
    tp = sum(1 for t, p in zip(yt, yp) if t and p)
    tn = sum(1 for t, p in zip(yt, yp) if not t and not p)
    fp = sum(1 for t, p in zip(yt, yp) if not t and p)
    fn = sum(1 for t, p in zip(yt, yp) if t and not p)

    def prf(t, f, g):
        p = t / (t + f) if t + f else 0.0
        r = t / (t + g) if t + g else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    p1, r1, f1 = prf(tp, fp, fn)
    p0, r0, f0 = prf(tn, fn, fp)
    return dict(correct=tp + tn, total=len(yt), accuracy=(tp + tn) / len(yt),
                macro_f1=(f1 + f0) / 2, balanced_acc=(r1 + r0) / 2,
                confusion=dict(tn=tn, fp=fp, fn=fn, tp=tp))


def main(a):
    rows = list(csv.DictReader(io.open(BASE / a.batch / "manifest.csv", encoding="utf-8-sig")))
    y = [r["parking_status"] == "violation" for r in rows]
    geo = [r["angle_status"] == "wrong_angle" or r["position_status"] == "outside" for r in rows]
    majority = sum(y) >= len(y) / 2

    ceiling = scores(y, geo)
    trivial = scores(y, [majority] * len(y))
    sig = sorted({(r["angle_status"], r["position_status"], r["clutter_status"])
                  for r, t, p in zip(rows, y, geo) if t != p})

    print(f"instances {len(y)}   violation {sum(y)} ({sum(y)/len(y)*100:.1f}%)")
    for name, s in (("geometric ceiling", ceiling), ("trivial baseline", trivial)):
        print(f"{name:<18} correct {s['correct']}/{s['total']}  acc {s['accuracy']:.4f}  "
              f"macro-F1 {s['macro_f1']:.4f}  balanced acc {s['balanced_acc']:.4f}")
    print(f"error signatures (angle, position, clutter): {sig}")

    out = {"note": "arithmetic on ground-truth labels, NOT a measured result",
           "ceiling_perfect_zones_no_clutter_rule": ceiling,
           "trivial_baseline": trivial,
           "error_signatures": [list(s) for s in sig]}
    p = BASE / "data" / "cvat" / "geometric_ceiling.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"saved: {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="data/cvat/batch1")
    main(ap.parse_args())
