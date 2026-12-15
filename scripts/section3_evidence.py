"""
Smart Park — Evidence package for Section 3 of the Springer Nature manuscript.

Builds, from the released dataset, the restricted tables the supervisor's
Section 3 requests ask for, in the columns of the supplied blank forms, and the
numbers quoted in Section3.tex:

    dist/section3_evidence/
      images.csv          image register (blank-forms/images.csv)
      instances.csv       instance crosswalk: original CVAT row -> permanent ID (blank-forms/instances.csv)
      splits.csv          fold register, 10 repeats x 5 folds + canonical split (blank-forms/splits.csv)
      audit.csv           all 25 automated QC outcomes + polygon repair (blank-forms/audit.csv)
      attribute_counts.csv, combinations.csv
      polygon_repair.csv  per-polygon change in area, centroid and orientation after repair
      neighbour_example.json  worked example for Request 11
      summary.json        every number quoted in Section3.tex

Also writes data/cvat/batch1_repaired/labels/ (repaired outlines) so the
polygon-geometry probe can be re-run on identical folds:
    python scripts/train_attribute_probe.py --batch data/cvat/batch1_repaired --features geom

Usage:
    python scripts/section3_evidence.py
"""
import csv
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from shapely.validation import make_valid

BASE = Path(__file__).resolve().parent.parent
REL = BASE / "dist" / "two_wheeler_compliance_v1.0"
OUT = BASE / "dist" / "section3_evidence"
SRC = BASE / "data" / "cvat" / "batch1"
REP = BASE / "data" / "cvat" / "batch1_repaired"


def code(r):
    return (("1" if r["angle_status"] == "wrong_angle" else "0")
            + ("1" if r["position_status"] == "outside" else "0")
            + ("1" if r["clutter_status"] == "yes" else "0"))


def axis_angle(poly):
    """Long-axis direction of the minimum rotated rectangle, degrees in [0, 180)."""
    rect = poly.minimum_rotated_rectangle
    xs, ys = rect.exterior.coords.xy
    e = [(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(2)]
    dx, dy = max(e, key=lambda v: v[0] ** 2 + v[1] ** 2)
    return math.degrees(math.atan2(dy, dx)) % 180


def repair(poly):
    """make_valid, keeping the largest polygonal part."""
    g = make_valid(poly)
    if g.geom_type == "Polygon":
        return g
    parts = [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]
    parts += [q for p in getattr(g, "geoms", []) if p.geom_type == "MultiPolygon" for q in p.geoms]
    return max(parts, key=lambda p: p.area)


def write(name, rows, header):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in header})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    images = list(csv.DictReader(open(REL / "metadata" / "images.csv", encoding="utf-8")))
    attrs = list(csv.DictReader(open(REL / "annotations" / "vehicle_attributes.csv", encoding="utf-8")))
    coco = json.load(open(REL / "annotations" / "instances_all.json", encoding="utf-8"))
    folds = json.load(open(REL / "splits" / "repeated_group_cv_folds.json", encoding="utf-8"))
    canon = json.load(open(REL / "splits" / "canonical_split_v1.json", encoding="utf-8"))
    qc = json.load(open(REL / "metadata" / "qc_report.json", encoding="utf-8"))
    img_by_int = {im["id"]: im for im in coco["images"]}
    ann_by_iid = {a["instance_id"]: a for a in coco["annotations"]}
    orig_name = {r["image_id"]: r["original_file_name"] for r in images}
    dup = {"campusA_s01_img0022": "dup01", "campusA_s01_img0030": "dup01"}
    S = {}

    # ── image register ──
    write("images.csv", [dict(
        site_id="campusA", session_id="s01", view_id="unrecorded", row_id="unrecorded",
        image_id=r["image_id"], width_px=r["width"], height_px=r["height"],
        capture_method="handheld phone photograph (not a video frame)", lighting="daylight (observed)",
        weather="unrecorded", markings="largely unmarked (not coded per image)", checksum=r["sha256"],
        retained=1, exclusion_reason="", duplicate_group=dup.get(r["image_id"], r["image_id"]))
        for r in images],
        "site_id,session_id,view_id,row_id,image_id,width_px,height_px,capture_method,lighting,weather,"
        "markings,checksum,retained,exclusion_reason,duplicate_group".split(","))

    # ── instance crosswalk ──
    inst_rows, by_image = [], {}
    for r in attrs:
        a = ann_by_iid[r["instance_id"]]
        im = img_by_int[a["image_id"]]
        x, y, w, h = a["bbox"]
        W, H = im["width"], im["height"]
        k = int(r["instance_id"].rsplit("obj", 1)[1])
        edge = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
        cx, cy = (x + w / 2) / W, (y + h / 2) / H
        by_image.setdefault(r["image_id"], []).append((r["instance_id"], cx, cy, code(r)))
        inst_rows.append(dict(
            site_id="campusA", image_id=r["image_id"], instance_id=r["instance_id"],
            original_id=f"{orig_name[r['image_id']]}#object_id={k}", polygon_index=k - 1, attribute_row=k,
            annotation_version="v1.0-pre (original, uncorrected)", vehicle_type="two-wheeler (type not coded)",
            eligibility=1, occlusion="not coded", truncation=("touches image edge" if edge else "no"),
            centroid_x=round(cx, 4), centroid_y=round(cy, 4),
            angle=int(r["angle_status"] == "wrong_angle"), position=int(r["position_status"] == "outside"),
            clutter=int(r["clutter_status"] == "yes"), overall=int(r["parking_status_derived"] == "violation"),
            uncertainty_reason="", correction="none"))
    write("instances.csv", inst_rows,
          "site_id,image_id,instance_id,original_id,polygon_index,attribute_row,annotation_version,vehicle_type,"
          "eligibility,occlusion,truncation,centroid_x,centroid_y,angle,position,clutter,overall,"
          "uncertainty_reason,correction".split(","))
    S["truncated_at_image_edge"] = sum(1 for r in inst_rows if r["truncation"] != "no")

    # ── counts ──
    counts = {k: Counter(r[k] for r in attrs) for k in ("angle_status", "position_status", "clutter_status")}
    write("attribute_counts.csv", [
        dict(site_id="campusA", attribute=k, positive=c[pos], negative=c[neg], unknown=0, denominator=len(attrs))
        for k, pos, neg, c in (("angle", "wrong_angle", "proper", counts["angle_status"]),
                               ("position", "outside", "inside", counts["position_status"]),
                               ("clutter", "yes", "no", counts["clutter_status"]))],
        ["site_id", "attribute", "positive", "negative", "unknown", "denominator"])
    combo = Counter(code(r) for r in attrs)
    write("combinations.csv", [dict(code=c, count=combo.get(c, 0)) for c in
                               ("000", "100", "010", "001", "110", "101", "011", "111")], ["code", "count"])
    S["combinations"] = dict(combo)
    S["checks"] = {"100+101": combo["100"] + combo["101"], "010+011": combo["010"] + combo["011"],
                   "110+111": combo["110"] + combo["111"],
                   "six_cells": sum(combo[c] for c in ("100", "010", "110", "101", "011", "111"))}

    # ── fold register ──
    split_rows = []
    canon_of = {}
    for part, ids in canon.get("partitions", canon.get("splits", {})).items():
        for i in ids:
            canon_of[i] = part
    for rep, v in folds["folds"].items():
        for iid, fold in v["assignment"].items():
            split_rows.append(dict(site_id="campusA", image_id=iid, session_id="s01", view_id="unrecorded",
                                   duplicate_group=dup.get(iid, iid), repeat=rep, fold=fold,
                                   partition=canon_of.get(iid, ""), model_version="see experiment_manifest.json"))
    write("splits.csv", split_rows,
          "site_id,image_id,session_id,view_id,duplicate_group,repeat,fold,partition,model_version".split(","))
    sep = [r for r, v in folds["folds"].items()
           if v["assignment"]["campusA_s01_img0022"] != v["assignment"]["campusA_s01_img0030"]]
    S["duplicate_pair"] = dict(images=["campusA_s01_img0022", "campusA_s01_img0030"],
                               correlation=0.9825, separated_in_repeats=len(sep), of=len(folds["folds"]),
                               instances=[len(by_image["campusA_s01_img0022"]), len(by_image["campusA_s01_img0030"])],
                               same_canonical_partition=canon_of.get("campusA_s01_img0022") == canon_of.get("campusA_s01_img0030"))
    dens = np.array([len(v) for v in by_image.values()])
    t1, t2 = np.percentile(dens, [100 / 3, 200 / 3])
    S["density"] = dict(low=int((dens <= t1).sum()), medium=int(((dens > t1) & (dens <= t2)).sum()),
                        high=int((dens > t2).sum()), cuts=[float(t1), float(t2)])

    # ── polygon repair ──
    if REP.exists():
        shutil.rmtree(REP)
    shutil.copytree(SRC, REP, ignore=shutil.ignore_patterns("images"))
    rep_rows = []
    for lab in sorted((REP / "labels").glob("*.txt")):
        lines = lab.read_text(encoding="utf-8").splitlines()
        stem = lab.stem
        image_id = next(i for i, n in orig_name.items() if Path(n).stem == stem)
        W, H = 960, 1280
        out = []
        for k, line in enumerate(lines, 1):
            p = line.split()
            xy = np.array(list(map(float, p[1:]))).reshape(-1, 2) * [W, H]
            poly = Polygon(xy)
            if poly.is_valid:
                out.append(line)
                continue
            fixed = repair(poly)
            d_ang = abs(axis_angle(fixed) - axis_angle(poly.buffer(0) if poly.buffer(0).area else fixed))
            d_ang = min(d_ang, 180 - d_ang)
            c0, c1 = poly.buffer(0).centroid, fixed.centroid
            rep_rows.append(dict(instance_id=f"{image_id}_obj{k:03d}", reason="self-intersection",
                                 area_before=round(poly.buffer(0).area, 1), area_after=round(fixed.area, 1),
                                 area_change_pct=round(100 * (fixed.area - poly.buffer(0).area) / max(poly.buffer(0).area, 1e-9), 3),
                                 centroid_shift_px=round(c0.distance(c1), 3),
                                 orientation_change_deg=round(d_ang, 3),
                                 vertices_before=len(xy), vertices_after=len(fixed.exterior.coords) - 1,
                                 valid_after=fixed.is_valid))
            ex = np.array(fixed.exterior.coords)[:-1] / [W, H]
            out.append("0 " + " ".join(f"{v:.6f}" for v in ex.ravel()))
        lab.write_text("\n".join(out) + "\n", encoding="utf-8")
    write("polygon_repair.csv", rep_rows, list(rep_rows[0].keys()))
    a = np.array([[r["area_change_pct"], r["centroid_shift_px"], r["orientation_change_deg"]] for r in rep_rows])
    S["polygon_repair"] = dict(
        repaired=len(rep_rows), unresolved=sum(1 for r in rep_rows if not r["valid_after"]),
        method="shapely make_valid, largest polygonal part kept; original outlines preserved in data/cvat/batch1",
        area_change_pct_median=float(np.median(np.abs(a[:, 0]))), area_change_pct_max=float(np.abs(a[:, 0]).max()),
        centroid_shift_px_median=float(np.median(a[:, 1])), centroid_shift_px_max=float(a[:, 1].max()),
        orientation_change_deg_median=float(np.median(a[:, 2])), orientation_change_deg_max=float(a[:, 2].max()))

    # ── QC audit ──
    write("audit.csv", [dict(site_id="campusA", check_id=k, version="v1.0-pre", status=v["status"],
                             denominator=v.get("of", v.get("rows", v.get("n", ""))),
                             issue_count=v.get("invalid", v.get("self_intersecting", v.get("pairs_above_threshold", 0)))
                             if v["status"] in ("fail", "flag") else 0,
                             affected_ids=";".join(v.get("examples", [])[:5]) if v["status"] == "fail" else
                             ("campusA_s01_img0022;campusA_s01_img0030" if v["status"] == "flag" else ""),
                             action=("repaired copy in data/cvat/batch1_repaired; originals preserved"
                                     if v["status"] == "fail" else
                                     "kept together in canonical split; separated in 7/10 CV repeats"
                                     if v["status"] == "flag" else ""),
                             unresolved_count=0 if v["status"] != "flag" else 1,
                             evidence_file="metadata/qc_report.json")
                        for k, v in qc["checks"].items()],
          "site_id,check_id,version,status,denominator,issue_count,affected_ids,action,unresolved_count,evidence_file".split(","))
    S["qc_summary"] = qc["summary"]

    # ── neighbour example (Request 11): a cluttered vehicle in a dense row ──
    best = None
    for iid, vs in by_image.items():
        if len(vs) < 8:
            continue
        P = np.array([[v[1], v[2]] for v in vs])
        for i, v in enumerate(vs):
            if v[3][2] != "1":
                continue
            d = np.linalg.norm(P - P[i], axis=1)
            d[i] = np.inf
            o = np.argsort(d)
            score = d[o[1]] - d[o[0]]
            if best is None or score > best[0]:
                best = (score, iid, i, o[0], o[1], d[o[0]], d[o[1]])
    _, iid, fi, n1, n2, d1, d2 = best
    vs = by_image[iid]
    S["neighbour_example"] = dict(
        image_id=iid, focal=vs[fi][0], focal_code=vs[fi][3], focal_xy=[round(vs[fi][1], 4), round(vs[fi][2], 4)],
        nearest=vs[n1][0], nearest_xy=[round(vs[n1][1], 4), round(vs[n1][2], 4)], nearest_distance=round(float(d1), 4),
        next_nearest=vs[n2][0], next_nearest_xy=[round(vs[n2][1], 4), round(vs[n2][2], 4)],
        next_nearest_distance=round(float(d2), 4),
        all_points=[[v[0], round(v[1], 4), round(v[2], 4)] for v in vs],
        note="centres of COCO boxes normalised by image width and height, as in the geometry features")
    json.dump(S["neighbour_example"], open(OUT / "neighbour_example.json", "w"), indent=2)
    json.dump(S, open(OUT / "summary.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in S.items() if k != "neighbour_example"}, indent=1))
    print("neighbour example:", {k: v for k, v in S["neighbour_example"].items() if k != "all_points"})


if __name__ == "__main__":
    main()
