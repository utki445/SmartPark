"""
Smart Park — photograph panels for Section 3 (docs/paper_sn/figures/*.png).

Every panel is a crop of an original 960x1280 campus photograph at NATIVE
resolution (never enlarged). The crop is 960 x 878 px, the aspect of the
template's 59 x 54 mm panel, so it prints at 960 px / (59 mm / 25.4) = 413 dpi.
The PNG carries 413 dpi metadata.

Redaction (before cropping, on the full photograph):
  * people: yolov8s-seg COCO class 0, whole box pixelated (10% padding);
  * number plates: data/models/plate_detector.pt run on the full image and on
    every annotated vehicle box, box pixelated (35% padding).
Automatic redaction can miss; every panel must still be checked by eye.

Panels
  site-a     wide view of one campus row (image chosen by inspection: whole
             shelter and both row ends visible, no people)
  case-XYZ   one focal vehicle per attribute code (angle, position, clutter):
             the largest fully visible instance with that code, each from a
             different photograph, excluding the near-duplicate pair and the
             site-a image. Focal outline yellow (4 px); other annotated
             vehicles thin white (1 px).

Selection, redaction counts and crop windows are written to
dist/section3_evidence/figure_register.csv (restricted: holds image IDs).

Usage:
    python scripts/section3_figures.py
"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO
import easyocr

OCR = easyocr.Reader(["en"], gpu=False, verbose=False)

BASE = Path(__file__).resolve().parent.parent
REL = BASE / "dist" / "two_wheeler_compliance_v1.0"
OUT = BASE / "docs" / "paper_sn" / "figures"
REG = BASE / "dist" / "section3_evidence" / "figure_register.csv"
W, H, CROP_H, DPI = 960, 1280, 878, 413
SITE_A = "campusA_s01_img0023"
EXCLUDE = {"campusA_s01_img0022", "campusA_s01_img0030", SITE_A}
CODES = ["000", "100", "010", "001"]
# Chosen by eye from the twelve largest single-part, non-edge candidates per code
# (outlines that merge two vehicles rejected). code: instance id.
CHOSEN = {
    "000": "campusA_s01_img0027_obj004",
    "100": "campusA_s01_img0075_obj002",
    "010": "campusA_s01_img0020_obj003",
    "001": "campusA_s01_img0090_obj004",
}
# Rejected on visual check (instance id: reason).
REJECT = {
    "campusA_s01_img0025_obj009": "outline merges two vehicles",
    "campusA_s01_img0031_obj006": "focal vehicle cut by the left image edge",
}
# Plates the detectors missed, found by eye (panel pixel coordinates x1, y1, x2, y2).
MANUAL = {
    "site-a": [(234, 565, 274, 596), (302, 526, 336, 554)],
    "case-100": [(175, 486, 215, 515), (662, 446, 700, 470), (914, 394, 950, 416)],
    "case-000": [(405, 426, 438, 450)],
}
MANUAL_OLD = {
    "site-a": [(234, 565, 274, 596), (302, 526, 336, 554)],
    "case-100": [(305, 452, 350, 484), (866, 384, 903, 410), (675, 420, 705, 442)],
    "case-010": [(556, 426, 600, 460), (694, 482, 740, 508)],
}


def pixelate(im, box, pad):
    x1, y1, x2, y2 = box
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = max(0, int(x1 - pw)), max(0, int(y1 - ph))
    x2, y2 = min(im.width, int(x2 + pw)), min(im.height, int(y2 + ph))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    region = im.crop((x1, y1, x2, y2))
    small = region.resize((max(1, min(6, (x2 - x1) // 12)), max(1, min(4, (y2 - y1) // 12))), Image.BILINEAR)
    small = region.resize((max(1, (x2 - x1) // 12), max(1, (y2 - y1) // 12)), Image.BILINEAR) if (x2 - x1) > 120 else small
    im.paste(small.resize(region.size, Image.NEAREST), (x1, y1))


def redact(im, vehicle_boxes, person_model, plate_model):
    arr = np.array(im)
    people = [b.xyxy[0].tolist() for b in person_model(arr, classes=[0], conf=0.25, verbose=False)[0].boxes]
    plates = [b.xyxy[0].tolist() for b in plate_model(arr, conf=0.10, verbose=False)[0].boxes]
    for (x, y, w, h) in vehicle_boxes:
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
        crop = arr[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        for b in plate_model(crop, conf=0.10, verbose=False)[0].boxes:
            a, c, d, e = b.xyxy[0].tolist()
            plates.append([a + x1, c + y1, d + x1, e + y1])
        for k in (2, 3):
            big = np.array(Image.fromarray(crop).resize((crop.shape[1] * k, crop.shape[0] * k), Image.BICUBIC))
            for b in plate_model(big, conf=0.03, verbose=False)[0].boxes:
                a, c, d, e = (v / k for v in b.xyxy[0].tolist())
                plates.append([a + x1, c + y1, d + x1, e + y1])
    text = 0
    for k in (1, 2):
        big = np.array(im.resize((im.width * k, im.height * k), Image.BICUBIC)) if k > 1 else arr
        for box, _, _ in OCR.readtext(big, text_threshold=0.3, low_text=0.2):
            xs, ys = [p[0] / k for p in box], [p[1] / k for p in box]
            bw, bh = max(xs) - min(xs), max(ys) - min(ys)
            if bw < 120 and bh < 70 and 0.8 <= bw / max(bh, 1) <= 6:  # plate-shaped text only
                plates.append([min(xs), min(ys), max(xs), max(ys)])
                text += 1
    for b in people:
        pixelate(im, b, 0.10)
    for b in plates:
        pixelate(im, b, 0.35)
    return len(people), len(plates)


def crop_window(cy):
    top = int(round(cy - CROP_H / 2))
    return max(0, min(H - CROP_H, top))


def main():
    coco = json.load(open(REL / "annotations" / "instances_all.json", encoding="utf-8"))
    img = {i["id"]: i for i in coco["images"]}
    attrs = {r["instance_id"]: r for r in csv.DictReader(open(REL / "annotations" / "vehicle_attributes.csv", encoding="utf-8"))}
    by_image = {}
    for a in coco["annotations"]:
        by_image.setdefault(img[a["image_id"]]["file_name"][:-4], []).append(a)

    def code(iid):
        r = attrs[iid]
        return (("1" if r["angle_status"] == "wrong_angle" else "0") + ("1" if r["position_status"] == "outside" else "0")
                + ("1" if r["clutter_status"] == "yes" else "0"))

    person_model = YOLO(str(BASE / "yolov8s-seg.pt"))
    plate_model = YOLO(str(BASE / "data" / "models" / "plate_detector.pt"))
    coco_cache = {}

    def blocked(image_id, box):
        """True if a detected person or bicycle overlaps this instance (riders, passing cycles)."""
        if image_id not in coco_cache:
            r = person_model(str(REL / "images" / f"{image_id}.jpg"), classes=[0, 1], conf=0.25, verbose=False)[0]
            coco_cache[image_id] = [(int(b.cls), b.xyxy[0].tolist()) for b in r.boxes]
        x, y, w, h = box
        for cls, (a, b, c, d) in coco_cache[image_id]:
            ix = max(0, min(x + w, c) - max(x, a)); iy = max(0, min(y + h, d) - max(y, b))
            inter = ix * iy
            if inter / (w * h) > (0.15 if cls == 0 else 0.5):
                return True
        return False

    # choose focal instances: largest fully visible instance with the code, no rider or bicycle overlap
    chosen, used = {}, set(EXCLUDE)
    for c in CODES:
        cands = []
        for a in coco["annotations"]:
            image_id = img[a["image_id"]]["file_name"][:-4]
            x, y, w, h = a["bbox"]
            if image_id in used or code(a["instance_id"]) != c or a["instance_id"] in REJECT:
                continue
            m = 2 if c[1] == "1" else 40  # every 'outside' vehicle lies within 40 px of the left/right edge
            if x < m or y < m or x + w > W - m or y + h > H - m:
                continue
            if w > 1.3 * h or len(a["segmentation"]) != 1:  # wide or multi-part outlines are usually merged vehicles
                continue
            cands.append((w * h, image_id, a))
        cands.sort(key=lambda t: -t[0])
        for _, image_id, a in cands:
            if not blocked(image_id, a["bbox"]):
                chosen[c] = (image_id, a)
                used.add(image_id)
                break

    OUT.mkdir(parents=True, exist_ok=True)
    REG.parent.mkdir(parents=True, exist_ok=True)
    reg = []

    by_iid = {a["instance_id"]: a for a in coco["annotations"]}
    for c, iid in CHOSEN.items():
        a = by_iid[iid]
        assert code(iid) == c, (iid, code(iid), c)
        chosen[c] = (img[a["image_id"]]["file_name"][:-4], a)
    jobs = [("site-a", SITE_A, None)] + [(f"case-{c}", *chosen[c]) for c in CODES]
    for name, image_id, focal in jobs:
        im = Image.open(REL / "images" / f"{image_id}.jpg").convert("RGB")
        anns = by_image[image_id]
        n_people, n_plates = redact(im, [a["bbox"] for a in anns], person_model, plate_model)
        if focal is not None:
            d = ImageDraw.Draw(im)
            for a in anns:
                if a["instance_id"] == focal["instance_id"]:
                    continue
                for seg in a["segmentation"]:
                    d.line(list(zip(seg[0::2], seg[1::2])) + [(seg[0], seg[1])], fill=(255, 255, 255), width=1)
            for seg in focal["segmentation"]:
                d.line(list(zip(seg[0::2], seg[1::2])) + [(seg[0], seg[1])], fill=(255, 214, 0), width=4, joint="curve")
            x, y, w, h = focal["bbox"]
            top = crop_window(y + h / 2)
        else:
            ys = [a["bbox"][1] + a["bbox"][3] / 2 for a in anns]
            top = crop_window(float(np.mean(ys)) - 120)  # keep the shelter roof above the row
        panel = im.crop((0, top, W, top + CROP_H))
        for box in MANUAL.get(name, []):
            pixelate(panel, box, 0.0)
        assert panel.size == (W, CROP_H)
        panel.save(OUT / f"{name}.png", dpi=(DPI, DPI))
        reg.append(dict(panel=f"{name}.png", image_id=image_id,
                        focal_instance=focal["instance_id"] if focal else "",
                        recorded_code=code(focal["instance_id"]) if focal else "",
                        crop_box=f"0,{top},{W},{top + CROP_H}", pixels=f"{W}x{CROP_H}",
                        dpi_at_59mm=DPI, enlarged="no", people_pixelated=n_people, plates_pixelated=n_plates,
                        visual_check="done; manual boxes: %d" % len(MANUAL.get(name, []))))
        print(name, image_id, focal["instance_id"] if focal else "", f"people={n_people} plates={n_plates}")

    with open(REG, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(reg[0].keys()))
        w.writeheader()
        w.writerows(reg)


if __name__ == "__main__":
    main()
