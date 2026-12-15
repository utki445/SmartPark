"""
Smart Park — Verify an exported dataset release.

Checks that every file matches checksums.sha256, that no file is unlisted,
that COCO annotations and vehicle_attributes.csv join one-to-one on
instance_id, and that no released JPEG carries EXIF/XMP/IPTC/comment segments.

Usage:
    python scripts/verify_release.py
    python scripts/verify_release.py dist/two_wheeler_compliance_v1.0
"""

import csv
import hashlib
import io
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from scripts.export_release import NAME, jpeg_segments  # noqa: E402


def main(root: Path) -> int:
    problems = []
    listed = {}
    for line in io.open(root / "checksums.sha256", encoding="utf-8"):
        h, rel = line.rstrip("\n").split("  ", 1)
        listed[rel] = h
    on_disk = {p.relative_to(root).as_posix() for p in root.rglob("*")
               if p.is_file() and p.name != "checksums.sha256"}
    for rel in sorted(on_disk - set(listed)):
        problems.append(f"unlisted file: {rel}")
    for rel, h in listed.items():
        p = root / rel
        if not p.exists():
            problems.append(f"missing file: {rel}")
        elif hashlib.sha256(p.read_bytes()).hexdigest() != h:
            problems.append(f"checksum mismatch: {rel}")

    coco = json.loads((root / "annotations" / "instances_all.json").read_text(encoding="utf-8"))
    attrs = [r["instance_id"] for r in csv.DictReader(
        io.open(root / "annotations" / "vehicle_attributes.csv", encoding="utf-8"))]
    inst = [a["instance_id"] for a in coco["annotations"]]
    if len(set(attrs)) != len(attrs) or len(set(inst)) != len(inst) or set(attrs) != set(inst):
        problems.append("COCO annotations and vehicle_attributes.csv do not join 1:1 on instance_id")

    for p in sorted((root / "images").glob("*.jpg")):
        data = p.read_bytes()
        for m, s, e in jpeg_segments(data):
            if m in (0xE1, 0xED, 0xFE):
                problems.append(f"metadata segment 0x{m:02X} left in {p.name}")

    qc = json.loads((root / "metadata" / "qc_report.json").read_text(encoding="utf-8"))
    print(f"files checked: {len(listed)}   annotations: {len(inst)}   attribute rows: {len(attrs)}")
    print(f"QC summary recorded at export: {qc['summary']}")
    for p in problems:
        print("PROBLEM:", p)
    print("release verified" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "dist" / NAME
    sys.exit(main(root))
