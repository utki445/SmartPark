"""
Smart Park — Vehicle Detector
YOLOv8-based two-wheeler detection with optional fine-tuned model support.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from ultralytics import YOLO
import logging
logger = logging.getLogger("smart_park")

from compliance.instance_features import mask_axis_angle, mask_orientation
from config.settings import (
    VEHICLE_CONFIDENCE, MODELS_DIR, TWO_WHEELER_CLASSES,
    VEHICLE_MODEL_PATH, FALLBACK_VEHICLE_MODEL, VEHICLE_MODEL,
)


class VehicleDetector:
    """Detects two-wheelers in parking area images using YOLOv8."""

    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize detector.

        Args:
            model_path: Explicit path to a fine-tuned model. When None, the
                        VEHICLE_MODEL setting decides: "custom" serves the
                        fine-tuned weights in data/models/, "stock" serves
                        COCO YOLOv8m with two-wheeler class filtering, and any
                        other value is treated as a path.

        Sets self.is_custom (single-class model, no class filtering) and
        self.model_name (reported by /api/system/status).
        """
        # Resolve which weights to serve. Previously this fell straight through
        # to stock COCO weights whenever no path was passed, so the fine-tuned
        # two-wheeler model shipped in data/models/ was never actually used by
        # the API. The choice is now explicit configuration, not an accident.
        choice = (model_path or VEHICLE_MODEL).strip()

        if choice.lower() == "stock":
            resolved = None
            reason = "VEHICLE_MODEL=stock requested"
        elif choice.lower() == "custom":
            resolved = VEHICLE_MODEL_PATH
            reason = f"custom weights missing at {VEHICLE_MODEL_PATH}"
        else:
            resolved = Path(choice)
            reason = f"weights not found at {resolved}"

        if resolved is not None and resolved.exists():
            self.model = YOLO(str(resolved))
            self.model_name = resolved.name
            # Decide class filtering from what the checkpoint actually
            # contains, not from how the path was spelled. Pointing
            # VEHICLE_MODEL at a stock COCO file by path used to mark it
            # "custom" and skip filtering, so the system reported people and
            # cars as two-wheelers. A single-class checkpoint is the
            # fine-tuned one; an 80-class checkpoint is stock COCO.
            n_classes = len(getattr(self.model, "names", {}) or {})
            self.is_custom = n_classes <= 2
            if self.is_custom:
                logger.info(f"Loaded fine-tuned two-wheeler model: {resolved} "
                            f"({n_classes} class(es))")
            else:
                logger.info(f"Loaded {resolved.name} as a stock {n_classes}-class "
                            f"COCO model; filtering to two-wheeler classes.")
        else:
            # Stock model — filter to the COCO motorcycle/bicycle classes.
            self.model = YOLO(FALLBACK_VEHICLE_MODEL)
            self.is_custom = False
            self.model_name = FALLBACK_VEHICLE_MODEL
            log = logger.info if resolved is None else logger.warning
            log(f"Serving stock {FALLBACK_VEHICLE_MODEL} with COCO "
                f"two-wheeler class filtering ({reason}).")

        self.confidence_threshold = VEHICLE_CONFIDENCE

    def detect(self, image: np.ndarray, conf: Optional[float] = None) -> List[Dict]:
        """
        Detect two-wheelers in an image.

        Args:
            image: BGR image (OpenCV format)
            conf: Override confidence threshold

        Returns:
            List of detections, each containing:
                - bbox: [x1, y1, x2, y2] in pixels
                - confidence: float
                - center: (cx, cy) center point
                - class_name: str
                - orientation_angle: estimated angle of the vehicle
        """
        conf = conf or self.confidence_threshold
        
        # Run inference
        if self.is_custom:
            # Custom model — all classes are two-wheelers
            results = self.model(image, conf=conf, verbose=False)
        else:
            # Pretrained — filter for two-wheeler classes only
            results = self.model(image, conf=conf, classes=TWO_WHEELER_CLASSES, verbose=False)

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            # A segmentation checkpoint also returns a mask per instance. Its
            # minimum-area rectangle gives a REAL orientation, which an
            # axis-aligned box cannot express. Measured on the annotated set,
            # using it lifts angle_status from 0.519 to 0.595 macro-F1
            # (data/cvat/seg_orientation.json).
            polys = None
            if getattr(result, "masks", None) is not None:
                polys = getattr(result.masks, "xy", None)

            for k, box in enumerate(boxes):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                class_name = result.names[class_id]

                # Calculate center point
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                # Estimate orientation angle from bounding box aspect ratio
                width = x2 - x1
                height = y2 - y1
                angle = self._estimate_orientation(width, height)

                polygon = None
                if polys is not None and k < len(polys):
                    xy = polys[k]
                    if xy is not None and len(xy) >= 3:
                        polygon = np.asarray(xy, dtype=np.float32)

                detections.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": round(confidence, 3),
                    "center": (int(cx), int(cy)),
                    "class_name": class_name,
                    "orientation_angle": angle,
                    "mask_polygon": polygon,
                    "mask_orientation": mask_orientation(polygon),   # learned-model feature
                    "mask_axis_angle": mask_axis_angle(polygon),     # rule engine, [0, 180)
                    "width": int(width),
                    "height": int(height),
                })

        logger.debug(f"Detected {len(detections)} two-wheelers")
        return detections

    def detect_with_tracking(self, image: np.ndarray, conf: Optional[float] = None) -> List[Dict]:
        """
        Detect and track two-wheelers across frames (for video/live feed).
        Uses ByteTrack integrated with YOLOv8.

        Returns detections with an additional 'track_id' field.
        """
        conf = conf or self.confidence_threshold

        if self.is_custom:
            results = self.model.track(image, conf=conf, persist=True, tracker="bytetrack.yaml", verbose=False)
        else:
            results = self.model.track(image, conf=conf, classes=TWO_WHEELER_CLASSES,
                                       persist=True, tracker="bytetrack.yaml", verbose=False)

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                class_name = result.names[class_id]
                track_id = int(box.id[0].cpu().numpy()) if box.id is not None else None

                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                width = x2 - x1
                height = y2 - y1
                angle = self._estimate_orientation(width, height)

                detections.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": round(confidence, 3),
                    "center": (int(cx), int(cy)),
                    "class_name": class_name,
                    "orientation_angle": angle,
                    "width": int(width),
                    "height": int(height),
                    "track_id": track_id,
                })

        return detections

    def _estimate_orientation(self, width: int, height: int) -> float:
        """
        Proxy value derived from the bounding box aspect ratio.

        WARNING — this is NOT a vehicle heading and must not be reported as one.
        It returns degrees(arctan2(h, w)) for the axis-aligned box, so its range
        is (0, 90) degrees and it changes with box shape, not with how the
        vehicle is actually pointing. Two vehicles at opposite headings produce
        the same value if their boxes have the same aspect ratio.

        It is retained because the MISALIGNED / WRONG_DIRECTION baseline rules
        consume it, and changing it would alter the documented baseline.
        A real orientation estimate needs oriented bounding boxes, segmentation
        or keypoints — see the project report, limitation L2.

        Returns a value in degrees, in the open interval (0, 90).
        """
        if height == 0:
            return 0.0
        aspect_ratio = width / height
        # Map aspect ratio to angle
        # AR > 1 → horizontal (0°), AR < 1 → vertical (90°), AR ≈ 1 → 45°
        angle = np.degrees(np.arctan2(height, width))
        return round(angle, 1)

    def annotate_image(self, image: np.ndarray, detections: List[Dict],
                       violations: Optional[List[Dict]] = None) -> np.ndarray:
        """
        Draw detection bounding boxes on image.
        Green = no violation, Red = violation, with labels.
        """
        annotated = image.copy()
        violation_bboxes = set()

        if violations:
            for v in violations:
                bbox = tuple(v.get("bbox", []))
                if bbox:
                    violation_bboxes.add(bbox)

        for n, det in enumerate(detections, 1):
            x1, y1, x2, y2 = det["bbox"]
            bbox_tuple = tuple(det["bbox"])
            is_violation = bbox_tuple in violation_bboxes

            # Colors
            color = (0, 0, 255) if is_violation else (0, 255, 0)  # Red / Green
            thickness = 3 if is_violation else 2

            # Draw bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            # Label
            # Numbered in detection order, which is also the order of the
            # per-vehicle cards on the dashboard.
            label = f"#{n} {det['confidence']:.2f}"
            if det.get("track_id") is not None:
                label = f"ID:{det['track_id']} {label}"

            # Label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Draw violation labels
        if violations:
            for v in violations:
                x1, y1, x2, y2 = v.get("bbox", [0, 0, 0, 0])
                vtype = v.get("violation_type", "VIOLATION")
                cv2.putText(annotated, vtype, (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        return annotated
