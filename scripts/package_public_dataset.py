"""
Smart Park — Builds the public download package for Google Drive.

    dist/SmartPark_Dataset_v1.0.0-pre.zip
      two_wheeler_compliance_v1.0/   dataset release (images, COCO, attributes,
                                     folds, metadata, datasheet, access terms)
      original_cvat_export/          the CVAT export the release was built from
      models/                        every model needed to reproduce the results
      results/                       result files and per-vehicle records
      README.txt                     what is where, and how it maps to the code

Run scripts/export_release.py first.

Usage:
    python scripts/package_public_dataset.py
"""
import hashlib
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "dist" / "SmartPark_Dataset_v1.0.0-pre.zip"
REL = BASE / "dist" / "two_wheeler_compliance_v1.0"

MODELS = {
    "models/attribute_classifier.pt": BASE / "data" / "models" / "attribute_classifier.pt",
    "models/plate_detector.pt": BASE / "data" / "models" / "plate_detector.pt",
    "models/vehicle_detector_finetuned.pt": BASE / "data" / "models" / "vehicle_detector.pt",
    "models/yolov8s-seg.pt": BASE / "yolov8s-seg.pt",
    "models/yolov8m.pt": BASE / "yolov8m.pt",
    "models/yolov8n-seg.pt": BASE / "yolov8n-seg.pt",
}

README = """SMART PARK - Two-Wheeler Parking Compliance Dataset and Models, v1.0.0-pre

Code and reproduction instructions: see the project's GitHub repository (README.md).
Access terms: two_wheeler_compliance_v1.0/LICENSE_DATA.txt. Research use with
citation; no open licence; faces and number plates are NOT redacted - do not try
to identify people or vehicle owners, and do not publish legible faces or plates.

two_wheeler_compliance_v1.0/
    images/                         100 campus photographs (960 x 1280)
    annotations/instances_*.json    COCO instance segmentation (all / train / val / test)
    annotations/vehicle_attributes.csv
                                    angle, position, clutter per vehicle, keyed by instance_id
    splits/repeated_group_cv_folds.json
                                    the 10 x 5 image-grouped folds used for every reported result
    metadata/images.csv, qc_report.json, checksums.sha256, datasheet.md,
    annotation_handbook.md, CITATION.cff

original_cvat_export/               the CVAT export (YOLO-seg polygons + attribute table)
                                    -> copy to <repo>/data/cvat/batch1/

models/                             -> copy the three files below to <repo>/data/models/
    attribute_classifier.pt         served learned model (configuration 2)
    plate_detector.pt               YOLO plate detector
    vehicle_detector_finetuned.pt   fine-tuned YOLOv8m (Table 17), rename to vehicle_detector.pt
    yolov8s-seg.pt, yolov8m.pt, yolov8n-seg.pt
                                    Ultralytics COCO weights used in the paper -> repo root

results/                            every result file behind the paper's tables
                                    -> copy to <repo>/data/cvat/
    system_level_records.csv        per-vehicle ledger: 1,114 annotated vehicles + 294 unmatched detections

SHA-256 checksums of every file in this archive: SHA256SUMS.txt
"""


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    assert REL.exists(), "run scripts/export_release.py first"
    entries = []
    for f in sorted(REL.rglob("*")):
        if f.is_file():
            entries.append((f"two_wheeler_compliance_v1.0/{f.relative_to(REL).as_posix()}", f))
    for f in sorted((BASE / "data" / "cvat" / "batch1").rglob("*")):
        if f.is_file():
            entries.append((f"original_cvat_export/{f.relative_to(BASE / 'data' / 'cvat' / 'batch1').as_posix()}", f))
    for arc, f in MODELS.items():
        assert f.exists(), f
        entries.append((arc, f))
    for f in sorted((BASE / "data" / "cvat").glob("*")):
        if f.is_file():
            entries.append((f"results/{f.name}", f))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    sums = []
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", README)
        for arc, f in entries:
            z.write(f, arc)
            sums.append(f"{sha(f)}  {arc}")
        z.writestr("SHA256SUMS.txt", "\n".join(sums) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(entries)} files)")
    print("sha256", sha(OUT))


if __name__ == "__main__":
    main()
