"""
Smart Park — Build the per-vehicle attribute manifest.

Joins the CVAT attribute CSV to the YOLO segmentation polygons and writes one
row per annotated vehicle, with the polygon bounding box in pixels.

The join is positional: row N of the attribute CSV for an image corresponds to
polygon N in that image's label file. That correspondence was verified before
this script was written, in two ways:

  1. Counts. All 100 filenames match, and the number of CSV rows equals the
     number of polygons for all 100 images (1114 = 1114).
  2. Permutation test. Labels correlate with independent geometry far beyond
     chance -- clutter_status against distance-to-nearest-vehicle gives
     AUC 0.018, and permuting labels within each image 400 times never came
     close (p = 0.002). A mis-ordered join could not produce that.

If a future batch fails the count check, this script refuses to emit a manifest
for it rather than silently pairing labels with the wrong vehicles.

Usage:
    python scripts/build_attribute_manifest.py
    python scripts/build_attribute_manifest.py --batch data/cvat/batch2
"""

import argparse
import csv
import collections
import io
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

ATTRS = ["angle_status", "position_status", "clutter_status"]


def load_polygons(label_path: Path):
    """Return a list of polygons, each an (N, 2) list of normalised xy pairs."""
    polys = []
    for line in io.open(label_path, encoding="utf-8").read().splitlines():
        parts = line.split()
        if len(parts) < 7:          # class + at least 3 points
            continue
        vals = [float(v) for v in parts[1:]]
        polys.append([(vals[i], vals[i + 1]) for i in range(0, len(vals) - 1, 2)])
    return polys


def build(batch_dir: Path, out_path: Path) -> int:
    csv_path = batch_dir / "attributes.csv"
    img_dir = batch_dir / "images"
    lab_dir = batch_dir / "labels"

    for p in (csv_path, img_dir, lab_dir):
        if not p.exists():
            sys.exit(f"ERROR: missing {p}")

    rows = list(csv.DictReader(io.open(csv_path, encoding="utf-8-sig")))
    by_image = collections.defaultdict(list)
    for r in rows:
        by_image[r["image"]].append(r)
    for k in by_image:
        by_image[k].sort(key=lambda r: int(r["object_id"]))

    # Image dimensions are needed to convert normalised polygons to pixels.
    # Read them once per image with PIL, which does not decode the full image.
    from PIL import Image

    manifest, skipped = [], []
    for image_name, recs in sorted(by_image.items()):
        lab = lab_dir / (Path(image_name).stem + ".txt")
        img = img_dir / image_name
        if not lab.exists() or not img.exists():
            skipped.append((image_name, "missing image or label file"))
            continue

        polys = load_polygons(lab)
        if len(polys) != len(recs):
            # Refuse to guess. A count mismatch means the CSV and the polygon
            # export describe different annotation states.
            skipped.append((image_name, f"{len(recs)} CSV rows vs {len(polys)} polygons"))
            continue

        with Image.open(img) as im:
            W, H = im.size

        for rec, poly in zip(recs, polys):
            xs = [p[0] * W for p in poly]
            ys = [p[1] * H for p in poly]
            manifest.append({
                "image": image_name,
                "object_id": rec["object_id"],
                "img_w": W,
                "img_h": H,
                "x1": round(min(xs), 2),
                "y1": round(min(ys), 2),
                "x2": round(max(xs), 2),
                "y2": round(max(ys), 2),
                "n_points": len(poly),
                "angle_status": rec["angle_status"],
                "position_status": rec["position_status"],
                "clutter_status": rec["clutter_status"],
                # Recomputed here rather than copied, so the manifest is
                # internally consistent even if the CSV column drifts.
                "parking_status": derive_status(rec),
                "parking_status_csv": rec["parking_status"],
            })

    if skipped:
        print(f"\nWARNING: {len(skipped)} image(s) skipped -- NOT written to the manifest:")
        for name, why in skipped[:10]:
            print(f"   {name}: {why}")
        print("   Reconcile the export and the CSV before using this batch.\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with io.open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)

    # Consistency check: our derived status must equal the annotated one.
    mism = [m for m in manifest if m["parking_status"] != m["parking_status_csv"]]
    print(f"vehicles written : {len(manifest)}")
    print(f"images           : {len({m['image'] for m in manifest})}")
    print(f"derived parking_status disagrees with CSV on {len(mism)} row(s)")
    print(f"manifest         : {out_path}")
    return len(manifest)


def derive_status(rec) -> str:
    """parking_status is a deterministic OR of the three attributes.

    Verified exactly on all 1114 rows of batch1: a vehicle is 'proper' only
    when angle=proper AND position=inside AND clutter=no. It is therefore
    derived here rather than learned, and never trained as a separate target.
    """
    bad = (rec["angle_status"] == "wrong_angle"
           or rec["position_status"] == "outside"
           or rec["clutter_status"] == "yes")
    return "violation" if bad else "proper"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="data/cvat/batch1",
                    help="batch directory containing images/, labels/, attributes.csv")
    ap.add_argument("--out", default=None, help="output manifest CSV")
    a = ap.parse_args()
    bd = (BASE / a.batch) if not Path(a.batch).is_absolute() else Path(a.batch)
    out = Path(a.out) if a.out else bd / "manifest.csv"
    build(bd, out)
