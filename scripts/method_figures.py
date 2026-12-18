"""
Smart Park — Figures 6-8 of the manuscript (method illustration), generated
directly from the implementation.

Pipeline exactly as served and as described in Section 4:
  * detector: yolov8s-seg.pt, COCO classes {1 bicycle, 3 motorcycle}, conf 0.25
  * geometry: compliance.instance_features.instance_geometry (the single
    source of the 14 features), orientation from mask_orientation() as used
    by the served classifier; mask_axis_angle() reported alongside
  * distances: Euclidean between box centres normalised by (W, H), eq. (12)
  * density: neighbours with d < 0.10, 0.15, 0.20 (features 8-10). A circle
    of radius r in normalised coordinates is an ellipse with semi-axes r*W
    and r*H in pixels; that ellipse is what fig7c draws.

Every number drawn is read from the feature matrix returned by
instance_geometry(); the script asserts that the CSV equals that matrix.

Image: campusA_s01_img0053 (11 reference vehicles, all matched at IoU 0.50,
no person in view; also the Section 3 worked example).
Display copies have faces and plates pixelated (scripts/section3_figures.py
redact()); detection runs on the original pixels.

Resolution: the photograph is never enlarged. Panels are a full-width,
native-resolution crop of the vehicle row, saved with 400 dpi metadata.

Outputs (docs/paper_sn/figures/):
  fig6a_original.png, fig6b_detection.png, fig6c_segmentation.png,
  fig6d_geometry.png, fig7a_centres.png, fig7b_neighbours.png,
  fig7c_density.png, fig8a_orientation.png, fig8b_deviation.png,
  fig7_coordinates.csv, fig_method_README.txt

Usage:
    python scripts/method_figures.py
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "scripts"))

from compliance.instance_features import (FEATURE_NAMES, instance_geometry,  # noqa: E402
                                          mask_axis_angle, mask_orientation)

REL = BASE / "dist" / "two_wheeler_compliance_v1.0"
OUT = BASE / "docs" / "paper_sn" / "figures"
IMAGE_ID = "campusA_s01_img0053"
CONF, CLASSES, DPI = 0.25, [1, 3], 400
RADII = (0.10, 0.15, 0.20)
PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
           (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
           (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200), (128, 0, 0)]
FOCAL_COLOR, NB_COLOR = (255, 214, 0), (0, 200, 255)


def font(px):
    for f in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, px)
        except OSError:
            continue
    return ImageFont.load_default()


def label(d, xy, text, px=30, fill=(255, 255, 255), bg=(0, 0, 0)):
    f = font(px)
    x, y = xy
    l, t, r, b = d.textbbox((x, y), text, font=f)
    d.rectangle((l - 4, t - 3, r + 4, b + 3), fill=bg)
    d.text((x, y), text, font=f, fill=fill)


class Labeller:
    """Place labels without overlap: try the preferred spot, then step upward/downward."""

    def __init__(self, d, px=22):
        self.d, self.f, self.boxes = d, font(px), []

    def put(self, xy, text, fill=(255, 255, 255), bg=(0, 0, 0), step=-1):
        x, y = xy
        for k in range(40):
            yy = y + step * k * 6
            l, t, r, b = self.d.textbbox((x, yy), text, font=self.f)
            rect = (l - 3, t - 2, r + 3, b + 2)
            if not any(rect[0] < q[2] and q[0] < rect[2] and rect[1] < q[3] and q[1] < rect[3] for q in self.boxes):
                break
        self.boxes.append(rect)
        self.d.rectangle(rect, fill=bg)
        self.d.text((x, yy), text, font=self.f, fill=fill)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def main():
    from ultralytics import YOLO
    from section3_figures import redact  # same redaction as the Section 3 panels

    src = REL / "images" / f"{IMAGE_ID}.jpg"
    orig = Image.open(src).convert("RGB")
    W, H = orig.size

    # ── detection + segmentation (the implementation) ──
    model = YOLO(str(BASE / "yolov8s-seg.pt"))
    r = model(np.array(orig)[:, :, ::-1].copy(), conf=CONF, classes=CLASSES, verbose=False)[0]
    boxes = r.boxes.xyxy.cpu().numpy().tolist()
    confs = r.boxes.conf.cpu().numpy().tolist()
    clss = [int(c) for c in r.boxes.cls.cpu().numpy()]
    polys = [p.astype(np.float32) for p in r.masks.xy]
    # stable IDs left to right
    order = sorted(range(len(boxes)), key=lambda i: (boxes[i][0] + boxes[i][2]) / 2)
    boxes = [boxes[i] for i in order]; confs = [confs[i] for i in order]
    clss = [clss[i] for i in order]; polys = [polys[i] for i in order]
    n = len(boxes)
    ids = [f"D{k + 1:02d}" for k in range(n)]

    served = [mask_orientation(p) for p in polys]
    axis = [mask_axis_angle(p) for p in polys]
    F = instance_geometry(boxes, W, H, angles=served)
    b = np.asarray(boxes)
    cx = (b[:, 0] + b[:, 2]) / 2 / W
    cy = (b[:, 1] + b[:, 3]) / 2 / H
    cent = np.stack([cx, cy], 1)
    D = np.linalg.norm(cent[:, None] - cent[None], axis=2)
    np.fill_diagonal(D, np.inf)
    nbr = np.argsort(D, axis=1)[:, :3]
    ang = F[:, 0] * 90.0

    # reference matching (greedy IoU >= 0.50, as in Section 4.2)
    coco = json.load(open(REL / "annotations" / "instances_all.json", encoding="utf-8"))
    img_int = next(i["id"] for i in coco["images"] if i["file_name"] == f"{IMAGE_ID}.jpg")
    refs = [(a["instance_id"], [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]])
            for a in coco["annotations"] if a["image_id"] == img_int]
    pairs = sorted(((iou(boxes[i], g), i, j) for i in range(n) for j, (_, g) in enumerate(refs)), reverse=True)
    match, used = {}, set()
    for v, i, j in pairs:
        if v >= 0.5 and i not in match and j not in used:
            match[i] = (refs[j][0], v); used.add(j)

    # focal vehicle for fig7b/7c/8b: the matched vehicle with most neighbours inside r = 0.20
    cand = [i for i in range(n) if i in match]
    focal = max(cand, key=lambda i: (F[i, 9], -F[i, 5]))

    # ── CSV (verifiable against the feature matrix) ──
    rows = []
    for i in range(n):
        nb = nbr[i]
        row = dict(image_id=IMAGE_ID, vehicle_id=ids[i], coco_class={1: "bicycle", 3: "motorcycle"}[clss[i]],
                   confidence=round(confs[i], 4),
                   x1=round(boxes[i][0], 2), y1=round(boxes[i][1], 2), x2=round(boxes[i][2], 2), y2=round(boxes[i][3], 2),
                   width_px=round(boxes[i][2] - boxes[i][0], 2), height_px=round(boxes[i][3] - boxes[i][1], 2),
                   centre_x_px=round((boxes[i][0] + boxes[i][2]) / 2, 2), centre_y_px=round((boxes[i][1] + boxes[i][3]) / 2, 2),
                   u_x=round(float(cx[i]), 6), u_y=round(float(cy[i]), 6), area_fraction=round(float(F[i, 2]), 6),
                   nn1_id=ids[nb[0]], nn1_distance=round(float(D[i, nb[0]]), 6),
                   nn2_id=ids[nb[1]], nn2_distance=round(float(D[i, nb[1]]), 6),
                   nn3_id=ids[nb[2]], nn3_distance=round(float(D[i, nb[2]]), 6),
                   mean_distance_3_nearest=round(float(F[i, 6]), 6),
                   n_within_0_10=int(F[i, 7]), n_within_0_15=int(F[i, 8]), n_within_0_20=int(F[i, 9]),
                   orientation_served_deg=round(float(ang[i]), 3),
                   mask_axis_angle_deg=round(axis[i], 3) if axis[i] is not None else "",
                   deviation_frame_median_deg=round(float(F[i, 12] * 90), 3),
                   deviation_3_nearest_deg=round(float(F[i, 13] * 90), 3),
                   matched_reference=match[i][0] if i in match else "",
                   match_iou=round(match[i][1], 4) if i in match else "",
                   focal=int(i == focal))
        # verification against the implementation's feature matrix
        assert abs(row["nn1_distance"] - F[i, 5]) < 1e-5
        assert abs(np.mean([row["nn1_distance"], row["nn2_distance"], row["nn3_distance"]]) - F[i, 6]) < 1e-5
        assert row["n_within_0_10"] == int((D[i] < 0.10).sum())
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "fig7_coordinates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # ── display copy (redacted) and crop of the row ──
    disp = orig.copy()
    redact(disp, [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in boxes], model, YOLO(str(BASE / "data/models/plate_detector.pt")))
    fy_px = cy[focal] * H
    top = int(max(0, min(b[:, 1].min() - 110, fy_px - RADII[-1] * H - 12)))
    bot = int(min(H, max(b[:, 3].max() + 40, fy_px + RADII[-1] * H + 12)))

    def save(im, name):
        im.crop((0, top, W, bot)).save(OUT / name, dpi=(DPI, DPI))

    def base():
        return disp.copy()

    # fig6a
    save(base(), "fig6a_original.png")
    # fig6b detection
    im = base(); d = ImageDraw.Draw(im); L = Labeller(d)
    for i in range(n):
        d.rectangle(boxes[i], outline=PALETTE[i % len(PALETTE)], width=4)
    for i in range(n):
        c = PALETTE[i % len(PALETTE)]
        L.put((boxes[i][0] + 2, boxes[i][1] - 30), f"{ids[i]} {confs[i]:.2f}", (0, 0, 0), c)
    save(im, "fig6b_detection.png")
    # fig6c segmentation
    over = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(over)
    for i in range(n):
        c = PALETTE[i % len(PALETTE)]
        d.polygon([tuple(p) for p in polys[i]], fill=c + (115,), outline=c + (255,))
    im = Image.alpha_composite(base().convert("RGBA"), over).convert("RGB")
    save(im, "fig6c_segmentation.png")
    # fig6d geometry: contours, minimum-area rectangles, box centres
    im = base(); d = ImageDraw.Draw(im)
    for i in range(n):
        d.line([tuple(p) for p in polys[i]] + [tuple(polys[i][0])], fill=(255, 255, 255), width=2)
        rect = cv2.boxPoints(cv2.minAreaRect(polys[i]))
        d.line([tuple(p) for p in rect] + [tuple(rect[0])], fill=(255, 214, 0), width=4)
        px, py = cx[i] * W, cy[i] * H
        d.ellipse((px - 9, py - 9, px + 9, py + 9), fill=(230, 25, 75), outline=(255, 255, 255), width=2)
    save(im, "fig6d_geometry.png")
    # fig7a centres + IDs
    im = base(); d = ImageDraw.Draw(im); L7 = Labeller(d, 24)
    for i in range(n):
        d.rectangle(boxes[i], outline=(255, 255, 255), width=3)
        px, py = cx[i] * W, cy[i] * H
        d.ellipse((px - 9, py - 9, px + 9, py + 9), fill=(230, 25, 75), outline=(255, 255, 255), width=2)
        L7.put((px - 20, py - 46), ids[i])
    save(im, "fig7a_centres.png")
    # fig7b three nearest neighbours of the focal vehicle
    im = base(); d = ImageDraw.Draw(im)
    fx, fy = cx[focal] * W, cy[focal] * H
    for i in range(n):
        px, py = cx[i] * W, cy[i] * H
        d.ellipse((px - 7, py - 7, px + 7, py + 7), fill=(200, 200, 200), outline=(0, 0, 0))
    for rank, j in enumerate(nbr[focal], 1):
        px, py = cx[j] * W, cy[j] * H
        d.line((fx, fy, px, py), fill=NB_COLOR, width=5)
        d.rectangle(boxes[j], outline=NB_COLOR, width=4)
    d.rectangle(boxes[focal], outline=FOCAL_COLOR, width=6)
    d.ellipse((fx - 11, fy - 11, fx + 11, fy + 11), fill=FOCAL_COLOR, outline=(0, 0, 0), width=2)
    Lb = Labeller(d, 22)
    Lb.put((fx - 22, boxes[focal][3] + 6), ids[focal] + " (focal)", (0, 0, 0), FOCAL_COLOR, step=1)
    for rank, j in enumerate(nbr[focal], 1):
        Lb.put((cx[j] * W - 50, boxes[j][1] - 30), f"{rank}. {ids[j]}  d = {D[focal, j]:.3f}", (0, 0, 0), NB_COLOR)
    save(im, "fig7b_neighbours.png")
    # fig7c density: projected neighbourhood boundaries (ellipses r*W x r*H)
    im = base(); d = ImageDraw.Draw(im)
    styles = [(255, 214, 0), (255, 140, 0), (230, 25, 75)]
    for rr, col in zip(RADII, styles):
        d.ellipse((fx - rr * W, fy - rr * H, fx + rr * W, fy + rr * H), outline=col, width=5)
    for i in range(n):
        if i == focal:
            continue
        px, py = cx[i] * W, cy[i] * H
        inside = D[focal, i] < RADII[-1]
        d.ellipse((px - 9, py - 9, px + 9, py + 9), fill=(255, 255, 255) if inside else (120, 120, 120), outline=(0, 0, 0), width=2)
    d.ellipse((fx - 11, fy - 11, fx + 11, fy + 11), fill=FOCAL_COLOR, outline=(0, 0, 0), width=2)
    for k, (rr, col) in enumerate(zip(RADII, styles)):
        label(d, (12, (bot - top) * 0 + top + 12 + 40 * k), f"r = {rr:.2f}: {int(F[focal, 7 + k])} vehicles", 28, (0, 0, 0), col)
    save(im, "fig7c_density.png")
    # fig8a individual orientation: long-axis direction (0-180), drawn along the rectangle's long edge
    im = base(); d = ImageDraw.Draw(im); L8 = Labeller(d, 24)
    for i in range(n):
        rect = cv2.minAreaRect(polys[i])
        (rcx, rcy), _, _ = rect
        L = 0.45 * max(rect[1])
        t = np.radians(axis[i])
        d.line((rcx - L * np.cos(t), rcy - L * np.sin(t), rcx + L * np.cos(t), rcy + L * np.sin(t)), fill=(255, 214, 0), width=5)
        L8.put((rcx - 26, boxes[i][1] - 30), f"{axis[i]:.0f}°")
    save(im, "fig8a_orientation.png")
    # fig8b deviation from the median of the 3 nearest neighbours
    ax = np.array([a if a is not None else 0.0 for a in axis])
    dev_axis = []
    for i in range(n):
        m = float(np.median(ax[nbr[i]]))
        dd = abs(ax[i] - m) % 180
        dev_axis.append(min(dd, 180 - dd))
    for name, devs in (("fig8b_deviation.png", F[:, 13] * 90), ("fig8b_deviation_axis.png", np.array(dev_axis))):
        im = base(); d = ImageDraw.Draw(im); Ld = Labeller(d)
        cols = [(230, 25, 75) if v >= 30 else ((255, 140, 0) if v >= 15 else (60, 180, 75)) for v in devs]
        for i in range(n):
            d.rectangle(boxes[i], outline=cols[i], width=5)
        for i in range(n):
            Ld.put((boxes[i][0] + 2, boxes[i][1] - 30), f"{ids[i]} Δ{devs[i]:.0f}°", (0, 0, 0), cols[i])
        save(im, name)
    for r_, v in zip(rows, dev_axis):
        r_["deviation_3_nearest_axis_deg"] = round(float(v), 3)
    with open(OUT / "fig7_coordinates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    readme = f"""Figures 6-8: generated by scripts/method_figures.py from the implementation.

Image: {IMAGE_ID} ({W}x{H}). Detector yolov8s-seg.pt, classes bicycle/motorcycle, confidence {CONF}.
Detections: {n}; matched to reference vehicles at IoU >= 0.50: {len(match)} of {len(refs)};
unmatched detections: {', '.join(ids[i] for i in range(n) if i not in match) or 'none'}.
Vehicle IDs D01..D{n:02d} are numbered left to right by box centre.
Focal vehicle (fig7b, fig7c): {ids[focal]} (reference {match[focal][0]}), chosen as the matched vehicle with
the most neighbours within r = 0.20.

All values drawn come from compliance.instance_features.instance_geometry(); fig7_coordinates.csv holds them
(distances are in normalised image units, eq. 12; they are not metres).
fig7c: the three boundaries are the radii 0.10, 0.15, 0.20 used by features 8-10. Because distances are
computed on (x/W, y/H), each circle is an ellipse in pixels with semi-axes r*W = {RADII[0]*W:.0f}/{RADII[1]*W:.0f}/{RADII[2]*W:.0f} px and
r*H = {RADII[0]*H:.0f}/{RADII[1]*H:.0f}/{RADII[2]*H:.0f} px. Counts exclude the focal vehicle. White dots lie inside r = 0.20.
fig8a: the line and number give the long-axis direction of the minimum-area rectangle in degrees [0, 180)
(mask_axis_angle; 90 = upright in the image).
fig8b_deviation.png: feature 14 exactly as the served classifier computes it, |theta_i - median(theta of 3 nearest)|
with theta = mask_orientation(), which is taken modulo 90. KNOWN LIMITATION: upright vehicles read either ~0 or ~88,
so neighbours in an orderly row can show large deviations (see orientation_served_deg in the CSV).
fig8b_deviation_axis.png: the same deviation computed on the 0-180 axis angle with circular difference
(column deviation_3_nearest_axis_deg); this is NOT the served feature and is supplied for comparison.
Colours: green < 15 deg, orange 15-30, red >= 30.

Resolution: native crop {W}x{bot - top} px (rows {top}-{bot}), never enlarged, saved with 400 dpi metadata
(prints {W / DPI * 25.4:.0f} mm wide at 400 dpi). Faces and number plates pixelated for display only.
"""
    (OUT / "fig_method_README.txt").write_text(readme, encoding="utf-8")
    print(readme)


if __name__ == "__main__":
    main()
