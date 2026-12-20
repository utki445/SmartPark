"""
Smart Park — Per-instance geometry features.

SINGLE SOURCE OF TRUTH. The learned attribute stage is fitted on raw detector
geometry, so training and serving must compute byte-identical features. This
module previously existed as two hand-synchronised copies, one in
scripts/eval_end_to_end.py and one in compliance/attribute_classifier.py, each
carrying a comment asking the reader to keep them the same. The trainer, the
evaluation harness and the runtime now all import from here instead.

Features are deliberately limited to what a detector can actually supply: the
instance's own shape and position, and the arrangement of its neighbours. No
appearance information is used, so the stage needs no per-camera calibration.

ORIENTATION

Column 0 is the instance's orientation. Where it comes from is the single most
important choice in this feature set, and it is measured rather than assumed
(data/cvat/seg_orientation.json, five folds grouped by image, yolov8s-seg):

    orientation source            angle   position  clutter
    box aspect-ratio proxy        0.519    0.773     0.580
    segmentation mask long axis    0.595    0.789     0.600

An axis-aligned box cannot express orientation, so with boxes alone the
channel falls back on degrees(arctan2(h, w)), which is shape, not angle. The
mask figure independently reproduces the 0.593 measured from the annotated
polygons, so ~0.59 is the real ceiling for angle_status here, and the box
proxy was giving up about 0.08 of it.

`angles` is therefore optional: pass mask orientations when the detector
supplies masks, and omit it to reproduce the box-only baseline exactly.
"""

from typing import List, Optional, Sequence

import numpy as np

# Feature count for the two configurations. Checkpoints record which they were
# fitted with so the runtime can refuse a mismatched pairing.
N_FEATURES = 14
N_FEATURES_WITH_BOX_ANGLE = 15

FEATURE_NAMES = [
    "orientation_over_90",        # mask long axis if available, else box proxy
    "aspect_ratio_over_10",
    "area_fraction_of_frame",
    "center_x_normalised",
    "center_y_normalised",
    "nearest_neighbour_distance",
    "mean_distance_3_nearest",
    "neighbours_within_0.10",
    "neighbours_within_0.15",
    "neighbours_within_0.20",
    "instances_in_frame",
    "area_over_frame_mean_area",
    "orientation_deviation_from_frame_median",
    "orientation_deviation_from_3_nearest",
]
FEATURE_NAMES_WITH_BOX_ANGLE = FEATURE_NAMES + ["box_proxy_orientation_over_90"]


def mask_axis_angle(polygon) -> Optional[float]:
    """Direction of the long axis of an instance mask, in degrees in [0, 180).

    Taken from the longest edge of the minimum-area rectangle, so a vehicle
    lying along the image x-axis reads about 0 and one along the y-axis about
    90. Opposite headings share a value (an axis has no front or back). This
    is the orientation the rule engine compares against a slot's expected
    angle; unlike mask_orientation() it separates perpendicular vehicles.
    """
    import cv2

    if polygon is None or len(polygon) < 3:
        return None
    rect = cv2.minAreaRect(np.asarray(polygon, np.float32))
    (w, h) = rect[1]
    if w < 1e-6 or h < 1e-6:
        return None
    pts = cv2.boxPoints(rect)
    edges = [pts[(i + 1) % 4] - pts[i] for i in range(2)]
    dx, dy = max(edges, key=lambda e: float(e[0] ** 2 + e[1] ** 2))
    return float(np.degrees(np.arctan2(dy, dx)) % 180.0)


def mask_orientation(polygon) -> Optional[float]:
    """Minimum-area-rectangle angle of an instance mask, in degrees in [0, 90).

    KNOWN LIMITATION: the intended long-axis correction is undone by the final
    modulo 90, so this value does not distinguish the long axis from the short
    one: a vehicle and the same vehicle turned through 90 degrees read alike.
    The served attribute classifier and every reported result were fitted on
    exactly this value, so it is kept unchanged here for train-serve
    consistency. Use mask_axis_angle() wherever a true axis direction is
    needed (the rule engine does). Replacing this feature requires retraining
    the classifier and re-running the orientation experiments.

    Returns None when no usable contour is available, which lets the caller
    fall back to the box proxy for that instance only.
    """
    import cv2

    if polygon is None or len(polygon) < 3:
        return None
    (_, _), (w, h), ang = cv2.minAreaRect(np.asarray(polygon, np.float32))
    if w < 1e-6 or h < 1e-6:
        return None
    if w < h:                       # express the LONG axis, not an arbitrary side
        ang += 90.0
    return float(ang % 90.0)


def instance_geometry(
    boxes: Sequence[Sequence[float]],
    width: int,
    height: int,
    angles: Optional[List[Optional[float]]] = None,
    include_box_angle: bool = False,
) -> np.ndarray:
    """Build the feature matrix for every instance in one frame.

    Args:
        boxes:  [x1, y1, x2, y2] per instance, in pixels.
        width:  frame width in pixels.
        height: frame height in pixels.
        angles: optional per-instance orientation in degrees, normally from
                mask_orientation(). None entries fall back to the box proxy.
        include_box_angle: append the box proxy as an extra feature, keeping
                the mask orientation in column 0.

    Returns:
        (n, 14) or (n, 15) float32 array. Features depend on neighbours, so
        this must be called once per frame over EVERY detected instance --
        scoring a subset changes the neighbourhood and therefore the features.
    """
    n = len(boxes)
    ncol = N_FEATURES_WITH_BOX_ANGLE if include_box_angle else N_FEATURES
    F = np.zeros((n, ncol), np.float32)
    if n == 0:
        return F

    b = np.asarray(boxes, np.float32)
    w = np.maximum(b[:, 2] - b[:, 0], 1.0)
    h = np.maximum(b[:, 3] - b[:, 1], 1.0)
    cx = (b[:, 0] + b[:, 2]) / 2.0 / width
    cy = (b[:, 1] + b[:, 3]) / 2.0 / height
    area = (w * h) / float(width * height)

    box_ang = np.degrees(np.arctan2(h, w))      # shape proxy, not true angle
    if angles is None:
        ang = box_ang
    else:
        ang = np.asarray([box_ang[i] if (i >= len(angles) or angles[i] is None)
                          else float(angles[i]) for i in range(n)], np.float32)

    cent = np.stack([cx, cy], 1)
    med = float(np.median(ang))

    for i in range(n):
        d = np.linalg.norm(cent - cent[i], axis=1)
        d[i] = 9e9                              # never count self as a neighbour
        # Up to three OTHER detections. With n = 2 or 3 fewer than three exist;
        # taking a fixed three would pull in the self placeholder (9e9) above
        # and the focal angle. Fixed 20 Dec 2026; identical for n >= 4.
        k = min(3, n - 1)
        near = np.sort(d)[:k]
        if n > 1:
            nb = np.argsort(d)[:k]
            dev_loc = float(abs(ang[i] - np.median(ang[nb])))
            nn_d = float(d.min())
            near_mean = float(near.mean())
        else:
            dev_loc, nn_d, near_mean = 0.0, 1.0, 1.0
        row = [ang[i] / 90.0, (w[i] / h[i]) / 10.0, area[i], cx[i], cy[i],
               nn_d, near_mean,
               float((d < 0.10).sum()), float((d < 0.15).sum()),
               float((d < 0.20).sum()),
               float(n), area[i] / max(area.mean(), 1e-9),
               abs(ang[i] - med) / 90.0, dev_loc / 90.0]
        if include_box_angle:
            row.append(box_ang[i] / 90.0)
        F[i] = row
    return F
