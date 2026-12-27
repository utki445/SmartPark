"""
Smart Park - Cache detector output for Site A or Site B (evaluation input only).

One JSON per (site, checkpoint, image size, NMS IoU) in build/detections/. Uses
the same call as scripts/eval_system_level.py: COCO classes {1,3}, confidence
floor 0.05; every consumer then keeps conf >= 0.25.

Usage: python scripts/siteb_detect.py --site B --weights yolov8s-seg.pt
       python scripts/siteb_detect.py --site B --weights yolo11x-seg.pt --imgsz 1280 --floor 0.25
"""
import argparse
import json
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from compliance.instance_features import mask_orientation  # noqa: E402

DIRS = {"A": BASE / "data/cvat/batch1/images", "B": BASE / "data/siteB_raw/Site_B_Final_135"}


def cache_path(site, weights, imgsz=640):
    return BASE / "build" / "detections" / f"site{site}_{Path(weights).stem}_{imgsz}.json"


def main(a):
    import cv2
    from ultralytics import YOLO
    if not (BASE / a.weights).exists():
        sys.exit(f"{a.weights} not present; not downloading it")
    model, out, t0 = YOLO(str(BASE / a.weights)), {}, time.time()
    files = sorted(DIRS[a.site].glob("*.jpg"))
    for i, f in enumerate(files, 1):
        img = cv2.imread(str(f)); H, W = img.shape[:2]
        r = model(img, conf=a.floor, iou=0.70, imgsz=a.imgsz, classes=[1, 3], verbose=False)[0]
        polys = getattr(r.masks, "xy", None) if r.masks is not None else None
        out[f.name] = dict(W=W, H=H, preds=[[float(v) for v in b.xyxy[0]] for b in r.boxes],
                           scores=[float(b.conf[0]) for b in r.boxes], cls=[int(b.cls[0]) for b in r.boxes],
                           angs=[mask_orientation(polys[k]) if polys is not None and k < len(polys) else None
                                 for k in range(len(r.boxes))])
        if i % 25 == 0:
            print(f"{a.site} {a.weights} {i}/{len(files)} {time.time() - t0:.0f}s", flush=True)
    p = cache_path(a.site, a.weights, a.imgsz); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out)); print("saved", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", choices="AB", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--floor", type=float, default=0.05)
    main(ap.parse_args())
