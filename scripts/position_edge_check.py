"""
Smart Park — How close is each annotated vehicle to the image boundary?

Answers the supervisor's question about the statement "all 231 outside-labelled
vehicles lie within 40 px of the left or right image edge".

Definition (pixels, image width W = 960, height H = 1280, origin top-left):
the vehicle's extent is the axis-aligned bounding box of its annotated
polygon, x_min = min_k x_k, x_max = max_k x_k (likewise y), taken over the
polygon vertices (x_k, y_k). This equals the COCO bbox in the release; the
script asserts it. The horizontal edge distance is

    d_LR = min(x_min, W - x_max)

i.e. the gap between the nearer side of the vehicle's extent and the nearer
of the left/right image edges. The statement tested is d_LR <= 40 for every
vehicle with position_status = outside. The top/bottom gap
d_TB = min(y_min, H - y_max) and the box-centre distance
d_centre = min(c_x, W - c_x) are reported alongside for comparison.

The box BOUNDARY (via polygon vertices) is used, not the box centre: a
vehicle cut by the frame edge has d_LR = 0 whatever its size.

Outputs:
    dist/section3_evidence/position_edge_distances.csv   one row per instance
    dist/section3_evidence/position_edge_summary.json

Usage:
    python scripts/position_edge_check.py
"""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
REL = BASE / "dist" / "two_wheeler_compliance_v1.0" / "annotations"
OUT = BASE / "dist" / "section3_evidence"
T = 40.0


def main():
    coco = json.load(open(REL / "instances_all.json", encoding="utf-8"))
    attrs = {r["instance_id"]: r for r in csv.DictReader(open(REL / "vehicle_attributes.csv", encoding="utf-8"))}
    imgs = {i["id"]: i for i in coco["images"]}
    rows = []
    for a in coco["annotations"]:
        im = imgs[a["image_id"]]
        W, H = im["width"], im["height"]
        pts = np.concatenate([np.asarray(s, float).reshape(-1, 2) for s in a["segmentation"]])
        x0, y0 = np.round(pts.min(0), 2)
        x1, y1 = np.round(pts.max(0), 2)
        bx, by, bw, bh = a["bbox"]
        assert abs(bx - x0) < 1.0 and abs(by - y0) < 1.0 and abs(bx + bw - x1) < 1.0 and abs(by + bh - y1) < 1.0, a["instance_id"]
        d_left, d_right = x0, W - x1
        d_top, d_bottom = y0, H - y1
        cx = (x0 + x1) / 2
        r = attrs[a["instance_id"]]
        rows.append(dict(
            instance_id=a["instance_id"], image=im["file_name"], width=W, height=H,
            position_status=r["position_status"],
            x_min=round(x0, 2), x_max=round(x1, 2), y_min=round(y0, 2), y_max=round(y1, 2),
            d_left=round(d_left, 2), d_right=round(d_right, 2),
            d_LR=round(min(d_left, d_right), 2), nearer_side="left" if d_left <= d_right else "right",
            d_top=round(d_top, 2), d_bottom=round(d_bottom, 2), d_TB=round(min(d_top, d_bottom), 2),
            d_centre_LR=round(min(cx, W - cx), 2),
            within_40_LR=int(round(min(d_left, d_right), 2) <= T),
            within_40_any=int(round(min(d_left, d_right, d_top, d_bottom), 2) <= T)))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "position_edge_distances.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    S = {"definition": "d_LR = min(x_min, W - x_max) over annotated polygon vertices; threshold 40 px; W=960",
         "threshold_px": T}
    for lab in ("outside", "inside"):
        g = [r for r in rows if r["position_status"] == lab]
        d = np.array([r["d_LR"] for r in g])
        S[lab] = dict(
            n=len(g),
            within_40_LR=int((d <= T).sum()),
            strictly_below_40_LR=int((d < T).sum()),
            touching_edge_LR_le_1px=int((d <= 1).sum()),
            within_40_any_edge=int(sum(r["within_40_any"] for r in g)),
            d_LR_max=float(d.max()), d_LR_median=float(np.median(d)),
            d_LR_quantiles={q: float(np.quantile(d, q / 100)) for q in (50, 90, 95, 99)},
            nearer_side=dict(Counter(r["nearer_side"] for r in g)),
            d_centre_LR_max=float(max(r["d_centre_LR"] for r in g)),
            images=len({r["image"] for r in g}))
    json.dump(S, open(OUT / "position_edge_summary.json", "w"), indent=2)
    print(json.dumps(S, indent=2))


if __name__ == "__main__":
    main()
