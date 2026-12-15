"""
Per-image latency of the served pipeline stages on the 100 annotated campus
images, on whatever hardware this runs on (CPU unless CUDA is available).

Times the two stages every request runs -- detection with masks, and the
learned attribute stage -- separately, after a warm-up image. Plate reading
runs only for geometric violations, which need configured zones, so it is not
part of the default request path and is not timed here. Evidence writing is
skipped (no files are created).

Run:  python scripts/measure_latency.py
Out:  data/cvat/latency.json
"""
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from compliance.attribute_classifier import AttributeClassifier  # noqa: E402
from detection.vehicle_detector import VehicleDetector          # noqa: E402

IMAGES = sorted((BASE / "data" / "cvat" / "batch1" / "images").glob("*.jpg"))
OUT = BASE / "data" / "cvat" / "latency.json"


def summary(xs):
    a = np.asarray(xs) * 1000.0
    return {"mean_ms": round(float(a.mean()), 1), "median_ms": round(float(np.median(a)), 1),
            "p95_ms": round(float(np.percentile(a, 95)), 1)}


def main():
    det = VehicleDetector()
    clf = AttributeClassifier()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    warm = cv2.imread(str(IMAGES[0]))
    clf.predict(det.detect(warm), warm.shape)

    t_det, t_attr, t_total, n_veh = [], [], [], []
    for p in IMAGES:
        img = cv2.imread(str(p))
        t0 = time.perf_counter()
        d = det.detect(img)
        t1 = time.perf_counter()
        clf.predict(d, img.shape)
        t2 = time.perf_counter()
        t_det.append(t1 - t0)
        t_attr.append(t2 - t1)
        t_total.append(t2 - t0)
        n_veh.append(len(d))

    res = {
        "images": len(IMAGES),
        "device": device,
        "processor": platform.processor(),
        "detector": det.model_name if hasattr(det, "model_name") else str(getattr(det, "model_path", "")),
        "vehicles_per_image_mean": round(float(np.mean(n_veh)), 2),
        "detection": summary(t_det),
        "attributes": summary(t_attr),
        "total": summary(t_total),
        "throughput_images_per_s": round(len(IMAGES) / float(np.sum(t_total)), 2),
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
