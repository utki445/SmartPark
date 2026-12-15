"""
Smart Park — Record operator-read plates for a specific photo (demo aid).

OCR cannot read the ~40 px plates in demo/faculty_parking.jpg, so the
operator reads them once, in advance, and records them here. They are keyed by
the photo's SHA-256 and by each vehicle's detected box, and the dashboard shows
them pre-filled and labelled "pre-entered by operator", never as OCR output.

Usage:
    python scripts/record_known_plates.py demo/faculty_parking.jpg 1=TN01AB1234 2=TN02CD5678 ...
    (vehicle numbers are the #n labels on the annotated image)
Output:
    demo/known_plates.json   (git-ignored: it holds real registration numbers)
"""
import hashlib
import json
import sys
from pathlib import Path

import cv2

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from detection.vehicle_detector import VehicleDetector  # noqa: E402

OUT = BASE / "demo" / "known_plates.json"


def main():
    img_path = Path(sys.argv[1])
    plates = dict(a.split("=", 1) for a in sys.argv[2:])
    data = img_path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    img = cv2.imread(str(img_path))
    dets = VehicleDetector().detect(img)
    entries = [{"vehicle": i, "bbox": d["bbox"], "plate": plates.get(str(i))}
               for i, d in enumerate(dets, 1)]
    table = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    table[sha] = {"image": img_path.name, "entries": entries}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(table, indent=2), encoding="utf-8")
    for e in entries:
        print(f"  #{e['vehicle']:>2} {e['bbox']}  {e['plate'] or '(not readable)'}")
    print(f"recorded {sum(1 for e in entries if e['plate'])} plate(s) for {img_path.name} ({sha[:12]}…)")


if __name__ == "__main__":
    main()
