"""
Smart Park — Export the campus dataset as a versioned research object.

Writes dist/two_wheeler_compliance_v1.0/ (gitignored):

  images/                          <image_id>.jpg, metadata segments removed
                                   losslessly (entropy-coded data untouched)
  annotations/instances_all.json   COCO instance segmentation (geometry only)
  annotations/vehicle_attributes.csv   compliance labels, keyed by instance_id
  splits/repeated_group_cv_folds.json  the exact folds the paper's experiments use
  splits/canonical_split_v1.json   seeded train/val/test for future users
                                   (NOT used by any reported result)
  metadata/images.csv, sessions.csv, qc_report.json
  reproducibility/requirements.lock, environment.txt, experiment_manifest.json
  README.md, datasheet.md, ...     copied from docs/dataset/
  checksums.sha256                 every released file

This is the only place where the positional CVAT correspondence (polygon on
line k of an image's label file <-> attribute row with object_id k) is
resolved, via scripts/dataset_ids.py. Every released file joins on
instance_id; the QC round-trip rebuilds data/cvat/batch1/manifest.csv from the
released COCO + attribute files by instance_id alone.

Usage:
    python scripts/export_release.py
    python scripts/export_release.py --out dist
"""

import argparse
import collections
import csv
import datetime
import hashlib
import io
import json
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from scripts.dataset_ids import SESSION, SITE, image_id, instance_id  # noqa: E402
from scripts.build_attribute_manifest import derive_status  # noqa: E402

NAME = "two_wheeler_compliance_v1.0"
VERSION = "1.0.0-pre"
BATCH = BASE / "data" / "cvat" / "batch1"
DOCS = BASE / "docs" / "dataset"
DOC_FILES = ["README.md", "datasheet.md", "CHANGELOG.md", "CITATION.cff",
             "LICENSE_DATA.txt", "LICENSE_CODE.txt", "annotation_handbook.md"]

ATTR_VOCAB = {
    "angle_status": ("proper", "wrong_angle"),
    "position_status": ("inside", "outside"),
    "clutter_status": ("no", "yes"),
    "parking_status": ("proper", "violation"),
}
GEOMETRY_SOURCE = "model-assisted: CVAT auto-annotation, yolov8n-seg"
ATTRIBUTE_SOURCE = "human, single annotator, pre-rubric"
RUBRIC_VERSION = "none (pre-rubric)"
CV_SEED, CV_FOLDS, CV_REPEATS = 42, 5, 10
NEAR_DUP_CORR = 0.95

# grouped_folds() shuffles the SET of images present in an experiment. Every
# experiment groups all 100 images, except the configuration-1 run with the
# fine-tuned detector (endtoend_custom_conf0.25.json), which only groups images
# with at least one matched detection. These 8 images have none (verified by
# re-running data/models/vehicle_detector.pt at conf 0.25, IoU 0.5: 423
# matched vehicles, as recorded in that result file), so that run's folds are
# grouped_folds over the remaining 92 images.
CUSTOM_DETECTOR_UNMATCHED = [
    "photo_11_2026-09-06_23-11-27.jpg", "photo_3_2026-09-06_23-11-27.jpg",
    "photo_5_2026-09-06_23-11-27.jpg", "photo_60_2026-09-06_23-11-31.jpg",
    "photo_72_2026-09-06_23-11-31.jpg", "photo_77_2026-09-06_23-11-31.jpg",
    "photo_84_2026-09-06_23-11-31.jpg", "photo_96_2026-09-06_23-11-32.jpg"]
_TS = re.compile(r"photo_\d+_(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})\.jpg$")


def sha256(path_or_bytes) -> str:
    h = hashlib.sha256()
    if isinstance(path_or_bytes, (bytes, bytearray)):
        h.update(path_or_bytes)
    else:
        with open(path_or_bytes, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


# ── lossless JPEG metadata removal ───────────────────────────────────

# APP1 = Exif or XMP, APP13 = IPTC/Photoshop, COM = free-text comment.
# APP0 (JFIF), APP2 (ICC colour profile) and APP14 (Adobe colour transform)
# are kept: they affect how pixels are decoded/displayed and carry no
# capture metadata.
_STRIP = {0xE1: "APP1", 0xED: "APP13", 0xFE: "COM"}


def jpeg_segments(data: bytes):
    """Yield (marker, start, end) for every header segment up to SOS."""
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG (missing SOI)")
    i = 2
    while i < len(data):
        if data[i] != 0xFF:
            raise ValueError(f"bad marker at byte {i}")
        while data[i + 1] == 0xFF:      # fill bytes
            i += 1
        m = data[i + 1]
        if m == 0xDA:                   # start of scan: rest is image data
            yield m, i, len(data)
            return
        if m == 0x01 or 0xD0 <= m <= 0xD7:
            yield m, i, i + 2
            i += 2
            continue
        L = int.from_bytes(data[i + 2:i + 4], "big")
        yield m, i, i + 2 + L
        i += 2 + L


def strip_metadata(data: bytes):
    """Return (clean_bytes, info). Only header segments are dropped."""
    out = bytearray(b"\xff\xd8")
    info = dict(had_exif=False, had_gps=False, had_xmp=False, had_iptc=False,
                had_comment=False, removed_segments=[], kept_segments=[])
    for m, s, e in jpeg_segments(data):
        payload = data[s + 4:e] if m != 0xDA else b""
        if m in _STRIP:
            info["removed_segments"].append(_STRIP[m])
            if m == 0xE1 and payload.startswith(b"Exif\x00\x00"):
                info["had_exif"] = True
            elif m == 0xE1:
                info["had_xmp"] = True
                if b"GPS" in payload:
                    info["had_gps"] = True
            elif m == 0xED:
                info["had_iptc"] = True
            else:
                info["had_comment"] = True
            continue
        if m != 0xDA:
            info["kept_segments"].append(f"0x{m:02X}")
        out += data[s:e]
    return bytes(out), info


def exif_has_gps(path: Path) -> bool:
    from PIL import Image
    with Image.open(path) as im:
        ex = im.getexif()
        try:
            return len(ex.get_ifd(0x8825)) > 0
        except Exception:
            return 0x8825 in ex


# ── geometry ─────────────────────────────────────────────────────────

def parse_label_file(path: Path):
    """All lines, unfiltered, so malformed lines are counted, not skipped."""
    polys, bad = [], 0
    for line in io.open(path, encoding="utf-8").read().splitlines():
        parts = line.split()
        if not parts:
            continue
        vals = [float(v) for v in parts[1:]]
        if len(vals) % 2:
            bad += 1
        polys.append(([(vals[i], vals[i + 1]) for i in range(0, len(vals) - 1, 2)],
                      int(parts[0])))
    return polys, bad


def shoelace(xs, ys) -> float:
    x, y = np.asarray(xs, np.float64), np.asarray(ys, np.float64)
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


# ── splits ───────────────────────────────────────────────────────────

def canonical_split(ids, components, seed=42, n_val=10, n_test=20):
    """Image-level split; near-duplicate images are kept in the same part."""
    rng = np.random.RandomState(seed)
    comps = sorted(components, key=lambda c: sorted(c)[0])
    order = rng.permutation(len(comps))
    parts = {"train": [], "val": [], "test": []}
    for k in order:
        c = sorted(comps[k])
        if len(parts["test"]) + len(c) <= n_test:
            parts["test"] += c
        elif len(parts["val"]) + len(c) <= n_val:
            parts["val"] += c
        else:
            parts["train"] += c
    return {k: sorted(v) for k, v in parts.items()}


# ── experiment manifest ──────────────────────────────────────────────

APPENDIX = "docs/latex/main.tex, Appendix table tab:repro"
RESPONSE = "docs/RESPONSE_TO_REVIEW.md, 'Reproducing everything above'"
EXPERIMENTS = {
    "annotation_provenance.json": ("scripts/annotation_provenance.py",
                                   "python scripts/annotation_provenance.py", [APPENDIX, RESPONSE]),
    "dataset_checks.json": ("scripts/dataset_checks.py",
                            "python scripts/dataset_checks.py", [APPENDIX]),
    "geometric_ceiling.json": ("scripts/derive_geometric_ceiling.py",
                               "python scripts/derive_geometric_ceiling.py", [APPENDIX]),
    "probe_cnn+geom_m1.6.json": ("scripts/train_attribute_probe.py",
                                 "python scripts/train_attribute_probe.py --features cnn+geom", [APPENDIX]),
    "probe_geom_m1.6.json": ("scripts/train_attribute_probe.py",
                             "python scripts/train_attribute_probe.py --features geom", [APPENDIX]),
    "probe_cnn_m1.6.json": ("scripts/train_attribute_probe.py",
                            "python scripts/train_attribute_probe.py --features cnn", [APPENDIX]),
    "endtoend_stock_conf0.25.json": ("scripts/eval_end_to_end.py",
                                     "python scripts/eval_end_to_end.py --model stock", [APPENDIX]),
    "endtoend_custom_conf0.25.json": ("scripts/eval_end_to_end.py",
                                      "python scripts/eval_end_to_end.py --model custom", [APPENDIX]),
    "control_gt_boxes.json": ("scripts/eval_end_to_end.py",
                              "python scripts/eval_end_to_end.py --model gt", [APPENDIX]),
    "system_level.json": ("scripts/eval_system_level.py",
                          "python scripts/eval_system_level.py --weights yolov8s-seg.pt --seg --repeats 10",
                          [APPENDIX, RESPONSE + " (lists it without arguments)"]),
    "controlled_ablation.json": ("scripts/eval_controlled_ablation.py",
                                 "python scripts/eval_controlled_ablation.py --no-seg", [APPENDIX, RESPONSE]),
    "seg_orientation.json": ("scripts/eval_seg_orientation.py",
                             "python scripts/eval_seg_orientation.py --weights yolov8s-seg.pt",
                             [APPENDIX, RESPONSE]),
    "detector_sweep.json": ("scripts/detector_sweep.py", "python scripts/detector_sweep.py",
                            ["not in the appendix table; command from the script's usage docstring"]),
    "attribute_model_card.json": ("scripts/train_attribute_model.py",
                                  "python scripts/train_attribute_model.py --seg --weights yolov8s-seg.pt",
                                  ["not in the appendix table; arguments from the served checkpoint's "
                                   "recorded configuration (yolov8s-seg, mask orientation, 15 features)"]),
    "experiment2_feasibility.json": (None, None,
                                     ["no producing script: a hand-written record of a blocked "
                                      "experiment, added in commit cc8f0a3"]),
}
EXPERIMENTS["feature_ablation_repeated.json"] = (
    "scripts/eval_feature_ablation_repeated.py",
    "python scripts/eval_feature_ablation_repeated.py",
    [APPENDIX])
for _c in ("0.15", "0.2", "0.25"):
    EXPERIMENTS[f"endtoend_yolov8n_conf{_c}.json"] = (
        "scripts/eval_end_to_end.py",
        f"python scripts/eval_end_to_end.py --model stock --weights yolov8n.pt --conf {_c}",
        ["not in the appendix table; command inferred from the output-naming rule in "
         "eval_end_to_end.py (endtoend_<weights stem>_conf<conf>.json)"])


def git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=BASE, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception as e:  # pragma: no cover
        return f"unavailable ({e})"


def experiment_manifest():
    head = git("rev-parse", "HEAD")
    entries = []
    for p in sorted((BASE / "data" / "cvat").glob("*.json")):
        script, cmd, src = EXPERIMENTS.get(p.name, (None, None, ["UNKNOWN: not mapped"]))
        rel = p.relative_to(BASE).as_posix()
        entries.append(dict(
            result_file=rel, sha256=sha256(p), producing_script=script, command=cmd,
            command_source=src,
            last_commit_touching_file=git("log", "-1", "--format=%H", "--", rel) or None,
            uncommitted_changes=bool(git("status", "--porcelain", "--", rel))))
    return dict(git_commit=head,
                working_tree_dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
                generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                common_protocol="seed 42; 5-fold CV grouped by image; configuration-2 "
                                "experiments repeat it 10 times with seed 42+r "
                                "(see splits/repeated_group_cv_folds.json)",
                results=entries)


# ── main ─────────────────────────────────────────────────────────────

def main(a):
    from PIL import Image

    out = (BASE / a.out / NAME) if not Path(a.out).is_absolute() else Path(a.out) / NAME
    if out.exists():
        shutil.rmtree(out)
    for d in ("images", "annotations", "splits", "metadata", "reproducibility"):
        (out / d).mkdir(parents=True)

    qc = collections.OrderedDict()

    def check(name, passed, **counts):
        status = passed if isinstance(passed, str) else ("pass" if passed else "fail")
        qc[name] = dict(status=status, **counts)

    # ---- source records
    rows = list(csv.DictReader(io.open(BATCH / "attributes.csv", encoding="utf-8-sig")))
    by_image = collections.defaultdict(list)
    for r in rows:
        by_image[r["image"]].append(r)
    for k in by_image:
        by_image[k].sort(key=lambda r: int(r["object_id"]))
    image_files = sorted(p.name for p in (BATCH / "images").glob("*.jpg"))
    names = sorted(set(image_files) | set(by_image))

    # ---- images
    img_meta, img_records = {}, []
    pix_mismatch, residual_meta = [], []
    for nm in names:
        iid = image_id(nm)
        src = BATCH / "images" / nm
        raw = src.read_bytes()
        clean, info = strip_metadata(raw)
        info["had_gps"] = info["had_gps"] or (info["had_exif"] and exif_has_gps(src))
        dst = out / "images" / f"{iid}.jpg"
        dst.write_bytes(clean)
        with Image.open(src) as a0, Image.open(dst) as a1:
            same = a0.size == a1.size and np.array_equal(np.asarray(a0.convert("RGB")),
                                                          np.asarray(a1.convert("RGB")))
            W, H = a1.size
            if len(a1.getexif()) or any(k in a1.info for k in ("exif", "xmp", "comment")):
                residual_meta.append(iid)
        if not same:
            pix_mismatch.append(iid)
        m = _TS.match(nm)
        ts = f"{m.group(1)}T{m.group(2)}:{m.group(3)}:{m.group(4)}" if m else ""
        img_meta[nm] = dict(image_id=iid, file_name=f"{iid}.jpg", original_file_name=nm,
                            sha256=sha256(dst), sha256_original=sha256(raw), width=W, height=H,
                            site=SITE, session=SESSION, filename_timestamp=ts,
                            had_exif=info["had_exif"], had_gps=info["had_gps"],
                            had_xmp=info["had_xmp"], had_iptc=info["had_iptc"],
                            had_comment=info["had_comment"],
                            removed_segments=";".join(info["removed_segments"]),
                            n_instances=len(by_image.get(nm, [])))

    # ---- COCO + attributes
    coco_images, coco_anns, attr_rows = [], [], []
    count_mismatch, bad_lines, noncontig, cls_nonzero = [], 0, [], 0
    for i, nm in enumerate(sorted(names, key=image_id), start=1):
        md = img_meta[nm]
        coco_images.append(dict(id=i, image_id_str=md["image_id"], file_name=md["file_name"],
                                original_file_name=nm, width=md["width"], height=md["height"]))
    img_int = {c["image_id_str"]: c["id"] for c in coco_images}

    ann_id = 0
    for nm in sorted(names, key=image_id):
        recs = by_image.get(nm, [])
        lab = BATCH / "labels" / (Path(nm).stem + ".txt")
        polys, bad = parse_label_file(lab) if lab.exists() else ([], 0)
        bad_lines += bad
        if [int(r["object_id"]) for r in recs] != list(range(1, len(recs) + 1)):
            noncontig.append(nm)
        if len(polys) != len(recs):
            count_mismatch.append((nm, len(recs), len(polys)))
            continue
        W, H = img_meta[nm]["width"], img_meta[nm]["height"]
        for rec, (poly, cls) in zip(recs, polys):
            cls_nonzero += cls != 0
            xs = [p[0] * W for p in poly]
            ys = [p[1] * H for p in poly]
            seg = [v for xy in zip(xs, ys) for v in xy]
            ann_id += 1
            inst = instance_id(nm, rec["object_id"])
            x0, y0 = min(xs), min(ys)
            coco_anns.append(dict(id=ann_id, instance_id=inst, image_id=img_int[image_id(nm)],
                                  category_id=1, segmentation=[seg],
                                  bbox=[x0, y0, max(xs) - x0, max(ys) - y0],
                                  area=shoelace(xs, ys), iscrowd=0))
            attr_rows.append(dict(instance_id=inst, image_id=image_id(nm),
                                  angle_status=rec["angle_status"],
                                  position_status=rec["position_status"],
                                  clutter_status=rec["clutter_status"],
                                  parking_status_derived=derive_status(rec),
                                  parking_status_recorded=rec["parking_status"],
                                  geometry_source=GEOMETRY_SOURCE,
                                  attribute_source=ATTRIBUTE_SOURCE,
                                  rubric_version=RUBRIC_VERSION))

    coco = dict(
        info=dict(description="Two-wheeler parking compliance dataset (campus site A, session 1). "
                              "Geometry only; compliance attributes are in vehicle_attributes.csv, "
                              "joined on instance_id.",
                  version=VERSION, year=2026,
                  contributor="Utkarsh Persai, Devansh Rathore, Arka Jyoti Mahaptra; "
                              "supervisor Dr Goutam Majumder (SCOPE)",
                  date_created=datetime.date.today().isoformat(),
                  geometry_source=GEOMETRY_SOURCE),
        licenses=[dict(id=0, name="Research access, no open licence (see LICENSE_DATA.txt)", url="")],
        images=coco_images, annotations=coco_anns,
        categories=[dict(id=1, name="two_wheeler", supercategory="vehicle")])
    for c in coco_images:
        c["license"] = 0
    (out / "annotations" / "instances_all.json").write_text(json.dumps(coco), encoding="utf-8")

    attr_fields = list(attr_rows[0].keys())
    with io.open(out / "annotations" / "vehicle_attributes.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=attr_fields)
        w.writeheader()
        w.writerows(sorted(attr_rows, key=lambda r: r["instance_id"]))

    # ---- near-duplicates (same signature as scripts/dataset_checks.py)
    import cv2
    ids_sorted = sorted(md["image_id"] for md in img_meta.values())
    sig = []
    for iid in ids_sorted:
        g = cv2.imread(str(out / "images" / f"{iid}.jpg"), cv2.IMREAD_GRAYSCALE)
        s = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        sig.append((s - s.mean()) / (s.std() + 1e-6))
    S = np.array(sig)
    C = S @ S.T / S.shape[1]
    iu = np.triu_indices(len(ids_sorted), 1)
    near = [(ids_sorted[i], ids_sorted[j], round(float(C[i, j]), 4))
            for i, j in zip(*iu) if C[i, j] > NEAR_DUP_CORR]
    parent = {k: k for k in ids_sorted}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    for x, y, _ in near:
        parent[find(x)] = find(y)
    comps = collections.defaultdict(set)
    for k in ids_sorted:
        comps[find(k)].add(k)

    # ---- metadata
    md_fields = list(next(iter(img_meta.values())).keys())
    with io.open(out / "metadata" / "images.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=md_fields)
        w.writeheader()
        w.writerows(sorted(img_meta.values(), key=lambda r: r["image_id"]))
    stamps = sorted(md["filename_timestamp"] for md in img_meta.values() if md["filename_timestamp"])
    with io.open(out / "metadata" / "sessions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["site", "session", "n_images", "filename_timestamp_first",
                    "filename_timestamp_last", "device", "notes"])
        w.writerow([SITE, SESSION, len(img_meta), stamps[0], stamps[-1], "not recorded",
                    "Single campus parking area. Filename timestamps span "
                    f"{stamps[0]} to {stamps[-1]} for all {len(img_meta)} images, so they record "
                    "when the files were saved/exported, not when each photo was taken; the "
                    "capture date and time were not recorded. No EXIF in any source file."])

    # ---- splits
    groups = sorted(names)          # exactly what the experiments group on
    from scripts.eval_end_to_end import grouped_folds
    folds = {}
    for r in range(CV_REPEATS):
        fa = grouped_folds(groups, CV_FOLDS, CV_SEED + r)
        folds[f"repeat_{r}"] = dict(seed=CV_SEED + r,
                                    assignment={image_id(g): int(f) for g, f in zip(groups, fa)})
    g92 = [g for g in groups if g not in set(CUSTOM_DETECTOR_UNMATCHED)]
    custom_folds = {image_id(g): int(f) for g, f in zip(g92, grouped_folds(g92, CV_FOLDS, CV_SEED))}
    (out / "splits" / "repeated_group_cv_folds.json").write_text(json.dumps(dict(
        description="Image-to-fold assignments used by every cross-validated result in the paper. "
                    "Generated by calling scripts.eval_end_to_end.grouped_folds(groups, k=5, "
                    "seed=42+r) on the sorted original filenames, r = 0..9. Single-run "
                    "(configuration 1) experiments use repeat_0 (seed 42). All vehicles of an "
                    "image share its fold.",
        k=CV_FOLDS, repeats=CV_REPEATS, base_seed=CV_SEED,
        group_unit="image", key="image_id", folds=folds,
        applies_to="every cross-validated result whose group set is all 100 images: "
                   "probe_*.json, control_gt_boxes.json, endtoend_stock_conf0.25.json, "
                   "endtoend_yolov8n_conf*.json, system_level.json, controlled_ablation.json, "
                   "seg_orientation.json (detector runs checked: every image has >= 1 matched "
                   "vehicle)",
        exceptions={"endtoend_custom_conf0.25.json": dict(
            reason="the fine-tuned detector matches no annotated vehicle in 8 images, so the "
                   "run groups only the other 92 and grouped_folds shuffles a different set",
            excluded_images=[image_id(n) for n in CUSTOM_DETECTOR_UNMATCHED],
            seed=CV_SEED,
            assignment=custom_folds)}), indent=2), encoding="utf-8")

    canon = canonical_split(ids_sorted, list(comps.values()), seed=42)
    (out / "splits" / "canonical_split_v1.json").write_text(json.dumps(dict(
        description="Seeded image-level train/val/test split (70/10/20 images, seed 42) for "
                    "future benchmark users. NOT used by any result reported in the paper, which "
                    "uses the repeated grouped CV folds in repeated_group_cv_folds.json. "
                    "Near-duplicate images (32x32 grey signature correlation > 0.95) are kept "
                    "in the same part.",
        seed=42, unit="image",
        counts={k: len(v) for k, v in canon.items()}, **canon), indent=2), encoding="utf-8")

    # Per-split COCO files for the canonical split (instances_all.json stays the
    # complete set; the paper's results use the CV folds, not this split).
    for part, members in canon.items():
        keep = set(members)
        imgs = [im for im in coco["images"] if im["image_id_str"] in keep]
        ids = {im["id"] for im in imgs}
        sub = dict(coco, images=imgs, annotations=[an for an in coco["annotations"] if an["image_id"] in ids])
        (out / "annotations" / f"instances_{part}.json").write_text(json.dumps(sub), encoding="utf-8")

    # ---- QC (re-read released files from disk)
    coco_r = json.loads((out / "annotations" / "instances_all.json").read_text(encoding="utf-8"))
    attrs_r = list(csv.DictReader(io.open(out / "annotations" / "vehicle_attributes.csv",
                                          encoding="utf-8")))
    meta_r = list(csv.DictReader(io.open(out / "metadata" / "images.csv", encoding="utf-8")))

    img_ids = [c["image_id_str"] for c in coco_r["images"]]
    inst_ids = [x["instance_id"] for x in coco_r["annotations"]]
    check("unique_image_id", len(set(img_ids)) == len(img_ids), n=len(img_ids),
          duplicates=len(img_ids) - len(set(img_ids)))
    check("unique_instance_id", len(set(inst_ids)) == len(inst_ids), n=len(inst_ids),
          duplicates=len(inst_ids) - len(set(inst_ids)))
    check("unique_coco_integer_ids",
          len({c["id"] for c in coco_r["images"]}) == len(coco_r["images"])
          and len({x["id"] for x in coco_r["annotations"]}) == len(coco_r["annotations"]))
    check("every_image_has_file_and_records",
          set(image_files) == set(by_image),
          images_on_disk=len(image_files), images_in_attributes=len(by_image),
          only_on_disk=sorted(set(image_files) - set(by_image)),
          only_in_attributes=sorted(set(by_image) - set(image_files)))
    check("label_lines_equal_attribute_rows", not count_mismatch and not bad_lines,
          attribute_rows=len(rows), polygons_exported=len(coco_r["annotations"]),
          images_with_count_mismatch=count_mismatch, malformed_label_lines=bad_lines)
    check("object_ids_contiguous_1_to_n", not noncontig, images_noncontiguous=noncontig)
    check("label_class_index_is_0", cls_nonzero == 0, nonzero=int(cls_nonzero))
    known = {c["id"] for c in coco_r["images"]}
    dangling = [x["instance_id"] for x in coco_r["annotations"] if x["image_id"] not in known]
    check("annotations_reference_existing_image", not dangling, dangling=len(dangling))
    inst_set, attr_set = set(inst_ids), [r["instance_id"] for r in attrs_r]
    check("attributes_join_one_to_one_on_instance_id",
          set(attr_set) == inst_set and len(attr_set) == len(set(attr_set)),
          coco_annotations=len(inst_set), attribute_rows=len(attr_set),
          only_in_coco=len(inst_set - set(attr_set)), only_in_attributes=len(set(attr_set) - inst_set))

    from shapely.geometry import Polygon
    from shapely.validation import explain_validity, make_valid
    size = {c["id"]: (c["width"], c["height"]) for c in coco_r["images"]}
    few, invalid, nonsimple, oob, bbox_bad, zero_area = [], [], [], [], [], []
    reasons = collections.Counter()
    repaired_kind = collections.Counter()
    area_ratio, dup_vertices = [], 0
    nverts = []
    for x in coco_r["annotations"]:
        seg = x["segmentation"][0]
        pts = list(zip(seg[0::2], seg[1::2]))
        nverts.append(len(pts))
        if len(pts) < 3:
            few.append(x["instance_id"])
            continue
        dup_vertices += sum(pts[i] == pts[i + 1] for i in range(len(pts) - 1))
        P = Polygon(pts)
        if not P.is_valid:
            invalid.append(x["instance_id"])
            reasons[re.sub(r"\[.*\]", "", explain_validity(P)).strip()] += 1
            # Diagnostic only (nothing released is repaired): how much would
            # a repair change the region?
            V = make_valid(P)
            repaired_kind[V.geom_type] += 1
            area_ratio.append(V.area / x["area"] if x["area"] else float("inf"))
        if not P.exterior.is_simple:
            nonsimple.append(x["instance_id"])
        if x["area"] <= 0:
            zero_area.append(x["instance_id"])
        W, H = size[x["image_id"]]
        xs, ys = seg[0::2], seg[1::2]
        if min(xs) < 0 or min(ys) < 0 or max(xs) > W or max(ys) > H:
            oob.append(x["instance_id"])
        bx, by, bw, bh = x["bbox"]
        eps = 1e-6
        if (min(xs) < bx - eps or min(ys) < by - eps or max(xs) > bx + bw + eps
                or max(ys) > by + bh + eps):
            bbox_bad.append(x["instance_id"])
    n_ann = len(coco_r["annotations"])
    check("polygon_min_3_vertices", not few, failing=len(few), of=n_ann,
          vertices_min=min(nverts), vertices_max=max(nverts),
          vertices_median=float(np.median(nverts)))
    check("polygon_valid_shapely", not invalid, invalid=len(invalid), of=n_ann,
          reasons=dict(reasons), examples=invalid[:10],
          consecutive_duplicate_vertices=int(dup_vertices),
          diagnostic_if_repaired=dict(
              shapely_make_valid_result_types=dict(repaired_kind),
              area_change_gt_1pct=int(sum(abs(r - 1) > 0.01 for r in area_ratio)),
              area_change_gt_5pct=int(sum(abs(r - 1) > 0.05 for r in area_ratio)),
              max_area_ratio=round(float(max(area_ratio)), 4) if area_ratio else None),
          note="reported as-is; no polygon was repaired. The polygons are traced mask "
               "contours (cv2.findContours style); invalidity is mostly one-pixel-wide "
               "strands and pinch points where the outline touches or crosses itself. "
               "COCO 'area' is the shoelace area of the ring as released.")
    check("polygon_non_self_intersecting", not nonsimple, self_intersecting=len(nonsimple),
          of=n_ann, examples=nonsimple[:10])
    check("polygon_positive_area", not zero_area, zero_area=len(zero_area), of=n_ann)
    check("coordinates_inside_image_bounds", not oob, out_of_bounds=len(oob), of=n_ann,
          examples=oob[:10])
    check("bbox_contains_polygon", not bbox_bad, failing=len(bbox_bad), of=n_ann)

    size_bad = []
    for c in coco_r["images"]:
        with Image.open(out / "images" / c["file_name"]) as im:
            if im.size != (c["width"], c["height"]):
                size_bad.append(c["image_id_str"])
    check("recorded_size_matches_file", not size_bad, mismatched=len(size_bad),
          of=len(coco_r["images"]),
          sizes=dict(collections.Counter(f"{c['width']}x{c['height']}" for c in coco_r["images"])))

    missing, outvocab = 0, 0
    for r in attrs_r:
        for k in ("angle_status", "position_status", "clutter_status"):
            missing += not r[k]
            outvocab += bool(r[k]) and r[k] not in ATTR_VOCAB[k]
        for k in ("parking_status_derived", "parking_status_recorded"):
            missing += not r[k]
            outvocab += bool(r[k]) and r[k] not in ATTR_VOCAB["parking_status"]
    check("no_missing_attribute", missing == 0 and outvocab == 0,
          missing_values=missing, values_outside_vocabulary=outvocab, rows=len(attrs_r))
    dis = [r["instance_id"] for r in attrs_r
           if r["parking_status_derived"] != r["parking_status_recorded"]]
    check("parking_status_derived_equals_recorded", not dis, disagreeing=len(dis),
          rows=len(attrs_r), examples=dis[:10])

    hraw = collections.defaultdict(list)
    for r in meta_r:
        hraw[r["sha256_original"]].append(r["image_id"])
    exact = [v for v in hraw.values() if len(v) > 1]
    check("exact_duplicate_images", not exact, duplicate_groups=exact)
    check("near_duplicate_images", "flag" if near else "pass", threshold=NEAR_DUP_CORR,
          pairs_checked=len(iu[0]), pairs_above_threshold=len(near),
          pairs=[dict(a=x, b=y, corr=c) for x, y, c in near],
          distinct_viewpoints=len(comps),
          handling="kept; placed in the same part of canonical_split_v1. In the CV folds "
                   "they are separate groups, as in the experiments.",
          mean_pairwise_corr=round(float(C[iu].mean()), 4))

    check("metadata_removed_losslessly", not pix_mismatch and not residual_meta,
          images=len(img_meta), decoded_pixels_differ=len(pix_mismatch),
          residual_metadata=len(residual_meta),
          source_had_exif=sum(m["had_exif"] for m in img_meta.values()),
          source_had_gps=sum(m["had_gps"] for m in img_meta.values()),
          source_had_xmp=sum(m["had_xmp"] for m in img_meta.values()),
          source_had_iptc=sum(m["had_iptc"] for m in img_meta.values()),
          source_had_comment=sum(m["had_comment"] for m in img_meta.values()),
          kept="APP0 (JFIF), APP2 (ICC colour profile), APP14 (Adobe), if present")

    dist = {}
    for k in ("angle_status", "position_status", "clutter_status", "parking_status_derived"):
        cnt = collections.Counter(r[k] for r in attrs_r)
        dist[k] = {v: dict(count=n, share=round(n / len(attrs_r), 4)) for v, n in sorted(cnt.items())}
    per_img = collections.Counter(r["image_id"] for r in attrs_r)
    check("attribute_distribution", "info", instances=len(attrs_r), distribution=dist,
          instances_per_image=dict(min=min(per_img.values()), max=max(per_img.values()),
                                   mean=round(len(attrs_r) / len(per_img), 2)))

    fold_ok = all(set(v["assignment"]) == set(ids_sorted) and
                  set(v["assignment"].values()) == set(range(CV_FOLDS))
                  for v in folds.values())
    fold_sizes = {k: dict(collections.Counter(v["assignment"].values())) for k, v in folds.items()}
    check("cv_folds_cover_every_image_once", fold_ok, repeats=CV_REPEATS,
          images_per_fold_repeat_0=fold_sizes["repeat_0"])
    allc = canon["train"] + canon["val"] + canon["test"]
    split_ok = sorted(allc) == ids_sorted and len(allc) == len(set(allc))
    near_together = all(any(x in p and y in p for p in canon.values()) for x, y, _ in near)
    check("canonical_split_disjoint_and_complete", split_ok and near_together,
          counts={k: len(v) for k, v in canon.items()}, near_duplicates_same_part=near_together)

    # round trip: rebuild manifest.csv from released COCO + attributes by instance_id
    orig_of = {r["image_id"]: r["original_file_name"] for r in meta_r}
    attr_by = {r["instance_id"]: r for r in attrs_r}
    img_by = {c["id"]: c for c in coco_r["images"]}
    rebuilt = []
    for x in coco_r["annotations"]:
        im = img_by[x["image_id"]]
        r = attr_by[x["instance_id"]]
        seg = x["segmentation"][0]
        xs, ys = seg[0::2], seg[1::2]
        rebuilt.append({
            "image": orig_of[im["image_id_str"]],
            "object_id": str(int(x["instance_id"].rsplit("_obj", 1)[1])),
            "img_w": str(im["width"]), "img_h": str(im["height"]),
            "x1": str(round(min(xs), 2)), "y1": str(round(min(ys), 2)),
            "x2": str(round(max(xs), 2)), "y2": str(round(max(ys), 2)),
            "n_points": str(len(xs)),
            "angle_status": r["angle_status"], "position_status": r["position_status"],
            "clutter_status": r["clutter_status"],
            "parking_status": r["parking_status_derived"],
            "parking_status_csv": r["parking_status_recorded"]})
    rebuilt.sort(key=lambda d: (d["image"], int(d["object_id"])))
    manifest = list(csv.DictReader(io.open(BATCH / "manifest.csv", encoding="utf-8-sig")))
    field_diff = collections.Counter()
    for a_, b_ in zip(rebuilt, manifest):
        for k in b_:
            if a_.get(k) != b_[k]:
                field_diff[k] += 1
    same_rows = sum(a_ == b_ for a_, b_ in zip(rebuilt, manifest))
    check("round_trip_reproduces_manifest",
          len(rebuilt) == len(manifest) and same_rows == len(manifest),
          rows_rebuilt=len(rebuilt), rows_manifest=len(manifest), identical_rows=same_rows,
          differing_fields=dict(field_diff),
          join="instance_id only (COCO annotations x vehicle_attributes.csv x metadata/images.csv)")

    n_fail = sum(v["status"] == "fail" for v in qc.values())
    report = dict(dataset=NAME, version=VERSION,
                  generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                  git_commit=git("rev-parse", "HEAD"),
                  summary=dict(checks=len(qc), passed=sum(v["status"] == "pass" for v in qc.values()),
                               failed=n_fail, flagged=sum(v["status"] == "flag" for v in qc.values()),
                               info=sum(v["status"] == "info" for v in qc.values())),
                  checks=qc)
    (out / "metadata" / "qc_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ---- reproducibility
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    (out / "reproducibility" / "requirements.lock").write_text(freeze.stdout, encoding="utf-8")
    # environment.yml for conda users; the pip lock above is the exact record.
    pins = [l.strip() for l in freeze.stdout.splitlines() if l.strip() and not l.startswith("-e")]
    (out / "reproducibility" / "environment.yml").write_text(
        "name: two_wheeler_compliance\nchannels:\n  - defaults\ndependencies:\n"
        f"  - python={sys.version.split()[0]}\n  - pip\n  - pip:\n"
        + "".join(f"      - {p}\n" for p in pins), encoding="utf-8")
    import importlib.metadata as ilm
    pk = []
    for p in ("numpy", "opencv-python", "pillow", "shapely", "torch", "torchvision",
              "ultralytics", "scikit-learn", "scipy"):
        try:
            pk.append(f"{p}=={ilm.version(p)}")
        except ilm.PackageNotFoundError:
            pk.append(f"{p}: not installed")
    (out / "reproducibility" / "environment.txt").write_text(
        f"python: {sys.version.split()[0]} ({platform.python_implementation()})\n"
        f"os: {platform.platform()}\n"
        f"machine: {platform.machine()}\n"
        f"git_commit: {git('rev-parse', 'HEAD')}\n"
        f"exporter: scripts/export_release.py ({VERSION})\n\nkey packages:\n" + "\n".join(pk) + "\n",
        encoding="utf-8")
    (out / "reproducibility" / "experiment_manifest.json").write_text(
        json.dumps(experiment_manifest(), indent=2), encoding="utf-8")

    # ---- documentation
    for f in DOC_FILES:
        src = DOCS / f
        if not src.exists():
            sys.exit(f"ERROR: missing documentation source {src}")
        shutil.copyfile(src, out / f)

    # ---- checksums (last)
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "checksums.sha256")
    with io.open(out / "checksums.sha256", "w", encoding="utf-8", newline="\n") as f:
        for p in files:
            f.write(f"{sha256(p)}  {p.relative_to(out).as_posix()}\n")

    # ---- console summary
    print(f"release: {out}")
    print(f"images {len(coco_r['images'])}   instances {n_ann}   files {len(files) + 1}")
    for k, v in qc.items():
        extra = {kk: vv for kk, vv in v.items() if kk != "status" and not isinstance(vv, (dict, list))}
        print(f"  [{v['status']:>4}] {k}  {extra}")
    print(f"QC: {report['summary']}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dist")
    sys.exit(main(ap.parse_args()))
