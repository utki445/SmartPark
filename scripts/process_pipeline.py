"""
Smart Park — Main Processing Pipeline
Orchestrates the full detection → compliance → ANPR → notification flow.
Can process static images, videos, or live camera feeds.
"""

import cv2
import asyncio
import json
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
import logging
logger = logging.getLogger("smart_park")

from config.settings import VIOLATIONS_DIR, ViolationType
from detection.vehicle_detector import VehicleDetector
from detection.plate_detector import PlateDetector
from compliance.zone_manager import ZoneManager
from compliance.compliance_checker import ComplianceChecker
from compliance.overnight_monitor import OvernightMonitor
from compliance.attribute_classifier import AttributeClassifier


class ParkingPipeline:
    """
    Main processing pipeline that ties all modules together.
    
    Flow: Image/Frame → Vehicle Detection → Compliance Check → 
          Plate Detection (for violations) → Results
    """

    def __init__(
        self,
        vehicle_model_path: Optional[str] = None,
        zone_config_path: Optional[str] = None,
        demo_mode: bool = False,
    ):
        logger.info("Initializing Smart Park Pipeline...")

        # Initialize modules
        self.vehicle_detector = VehicleDetector(model_path=vehicle_model_path)
        self.plate_detector = PlateDetector()
        self.zone_manager = ZoneManager(config_path=zone_config_path)
        self.compliance_checker = ComplianceChecker(self.zone_manager)
        self.overnight_monitor = OvernightMonitor(demo_mode=demo_mode)
        # Learned per-vehicle stage. Runs alongside the geometric rules
        # rather than replacing them, so the two can be compared on the
        # same frame. Needs no per-camera zone configuration.
        self.attribute_classifier = AttributeClassifier()

        self._frame_count = 0
        logger.info("Pipeline initialized successfully")

    def process_image(self, image: np.ndarray, extract_plates: bool = True) -> Dict:
        """
        Process a single image through the full pipeline.
        
        Args:
            image: BGR image (OpenCV format)
            extract_plates: Whether to run ANPR on violating vehicles
            
        Returns:
            Dict with:
                - detections: all detected vehicles
                - violations: detected violations
                - plates: extracted plate info for violating vehicles
                - annotated_image: image with overlays
                - summary: violation summary stats
        """
        self._frame_count += 1
        timestamp = datetime.now()

        # Step 1: Detect all two-wheelers
        detections = self.vehicle_detector.detect(image)
        logger.info(f"Frame {self._frame_count}: {len(detections)} vehicles detected")

        # Step 2a: Geometric compliance (needs operator-defined zones)
        violations = self.compliance_checker.check_all(detections)
        logger.info(f"Frame {self._frame_count}: {len(violations)} geometric violations")

        # Step 2b: Learned per-vehicle attributes (needs no zone configuration).
        # Only attributes whose cross-validated performance supports acting on
        # them are turned into violations; the rest are reported for information.
        attribute_results = self.attribute_classifier.predict(detections, image.shape)
        learned_violations = []
        for det, pred in zip(detections, attribute_results):
            if not pred["actionable_violation"]:
                continue
            fired = [f for f in pred["fired"] if pred["attributes"][f]["actionable"]]
            learned_violations.append({
                "violation_type": pred["violation_types"][0],
                "bbox": det["bbox"],
                "center": det["center"],
                "source": "learned",
                "details": {
                    "message": "Learned per-vehicle attribute: "
                               + ", ".join(f"{f}={pred['attributes'][f]['value']}" for f in fired),
                    "attributes": {k: v["value"] for k, v in pred["attributes"].items()},
                    "probabilities": {k: v["probability"] for k, v in pred["attributes"].items()},
                },
                "severity": "medium",
            })
        for v in violations:
            v.setdefault("source", "geometric")
        logger.info(f"Frame {self._frame_count}: {len(learned_violations)} learned violations")

        # Step 3: Extract plates for violating vehicles
        plates = []
        # Plates are read for every flagged vehicle, from either engine: with
        # no zones configured the learned stage is the only source of findings.
        if extract_plates and (violations or learned_violations):
            plates = self._extract_violation_plates(image, list(violations) + list(learned_violations))

        # Step 4: Generate annotated image
        # Annotate and store evidence for findings from EITHER engine. Using
        # only the geometric list meant that when no zones were configured --
        # the case the learned stage exists to handle -- violations were saved
        # with no evidence image.
        all_violations = list(violations) + list(learned_violations)
        annotated = self._create_annotated_image(image, detections, all_violations)

        # Step 5: Save violation evidence
        evidence_paths = self._save_evidence(annotated, all_violations, timestamp)

        # Step 6: Generate summary
        summary = self.compliance_checker.generate_summary(all_violations)

        return {
            "detections": detections,
            "violations": violations,
            "learned_violations": learned_violations,
            "attribute_results": attribute_results,
            "plates": plates,
            "annotated_image": annotated,
            "summary": summary,
            "evidence_paths": evidence_paths,
            "timestamp": timestamp.isoformat(),
            "frame_number": self._frame_count,
        }

    def process_video_frame(self, frame: np.ndarray) -> Dict:
        """
        Process a single video frame with tracking (for live feed / video).
        Includes overnight monitoring.
        """
        self._frame_count += 1
        timestamp = datetime.now()

        # Step 1: Detect + Track
        detections = self.vehicle_detector.detect_with_tracking(frame)

        # Step 2: Compliance check
        violations = self.compliance_checker.check_all(detections)

        # Step 3: Overnight check
        overnight_violations = self.overnight_monitor.update(detections, timestamp)
        violations.extend(overnight_violations)

        # Step 4: Annotate
        annotated = self._create_annotated_image(frame, detections, violations)

        # Step 5: Summary
        summary = self.compliance_checker.generate_summary(violations)
        duration_report = self.overnight_monitor.get_duration_report()

        return {
            "detections": detections,
            "violations": violations,
            "annotated_image": annotated,
            "summary": summary,
            "duration_report": duration_report,
            "timestamp": timestamp.isoformat(),
            "frame_number": self._frame_count,
        }

    def process_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        frame_skip: int = 5,
        max_frames: Optional[int] = None,
        callback=None,
    ) -> Dict:
        """
        Process an entire video file.
        
        Args:
            video_path: Path to video file
            output_path: Path to save annotated video (optional)
            frame_skip: Process every Nth frame (for speed)
            max_frames: Maximum frames to process (None = all)
            callback: Optional callback function(frame_result) for real-time updates
            
        Returns:
            Aggregated results dict
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(f"Processing video: {video_path}")
        logger.info(f"Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}")

        # Video writer for output
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps // frame_skip, (width, height))

        all_violations = []
        frame_idx = 0
        processed = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if max_frames and processed >= max_frames:
                break

            if frame_idx % frame_skip == 0:
                result = self.process_video_frame(frame)
                all_violations.extend(result["violations"])
                processed += 1

                if writer:
                    writer.write(result["annotated_image"])

                if callback:
                    callback(result)

                if processed % 50 == 0:
                    logger.info(f"Processed {processed} frames ({frame_idx}/{total_frames})")

            frame_idx += 1

        cap.release()
        if writer:
            writer.release()

        logger.info(f"Video processing complete: {processed} frames, "
                    f"{len(all_violations)} total violations")

        return {
            "total_frames": frame_idx,
            "processed_frames": processed,
            "total_violations": len(all_violations),
            "violations": all_violations,
        }

    def _extract_violation_plates(self, image: np.ndarray, violations: List[Dict]) -> List[Dict]:
        """Extract license plates for vehicles with violations."""
        plates = []
        seen_bboxes = set()

        for v in violations:
            bbox_key = tuple(v["bbox"])
            if bbox_key in seen_bboxes:
                continue
            seen_bboxes.add(bbox_key)

            x1, y1, x2, y2 = v["bbox"]
            # Add padding for plate visibility
            h, w = image.shape[:2]
            pad_x = int((x2 - x1) * 0.1)
            pad_y = int((y2 - y1) * 0.1)
            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(w, x2 + pad_x)
            y2 = min(h, y2 + pad_y)

            vehicle_crop = image[y1:y2, x1:x2]
            if vehicle_crop.size == 0:
                continue

            plate_result = self.plate_detector.detect_and_read(vehicle_crop)
            plate_result["violation_bbox"] = v["bbox"]
            plate_result["violation_type"] = v["violation_type"]
            plates.append(plate_result)

        return plates

    def _create_annotated_image(
        self, image: np.ndarray,
        detections: List[Dict],
        violations: List[Dict],
    ) -> np.ndarray:
        """Create fully annotated image with zones, detections, and violations."""
        # Draw parking zones first
        annotated = self.zone_manager.draw_zones(image, alpha=0.2)

        # Draw detections and violations
        annotated = self.vehicle_detector.annotate_image(annotated, detections, violations)

        # Add info bar at top
        info_text = (
            f"Vehicles: {len(detections)} | "
            f"Violations: {len(violations)} | "
            f"Frame: {self._frame_count}"
        )
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 35), (30, 30, 30), -1)
        cv2.putText(annotated, info_text, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2)

        return annotated

    def _save_evidence(
        self, annotated: np.ndarray,
        violations: List[Dict],
        timestamp: datetime,
    ) -> List[str]:
        """Save violation evidence images."""
        paths = []
        if not violations:
            return paths

        ts = timestamp.strftime("%Y%m%d_%H%M%S")
        evidence_path = VIOLATIONS_DIR / ts
        evidence_path.mkdir(parents=True, exist_ok=True)

        # Save full annotated frame.
        # The returned path is RELATIVE to VIOLATIONS_DIR (e.g.
        # "20260906_223000/full_frame.jpg"). Absolute paths used to be stored in
        # the database, which made evidence unreachable from the /evidence
        # static mount and non-portable between machines.
        full_path = evidence_path / "full_frame.jpg"
        cv2.imwrite(str(full_path), annotated)
        paths.append(f"{ts}/full_frame.jpg")

        return paths
